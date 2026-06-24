'''
Gap analysis and resume emphasis recommendation
Uses LLM to analyze match results and give recommendations for a given listing
'''

import concurrent.futures
from langchain_core.prompts import PromptTemplate
from loguru import logger
from src.llm_provider import Provider, get_llm, PROVIDER_LABELS


RECOMMENDATION_PROMPT = '''You are a career strategy advisor. Given a job listing's requirements and a candidate's
resume match analysis, provide a targeted recommendation. The candidate has several resume versions, each catered to a different position e.g. data scientist, ML scientist, etc.

### Job listing
Title: {title}
Company: {company}
Location: {location} ({work_mode})

### Required qualifications
{requirements}

### Matched skills (from resume)
{matched_skills}

### Gaps
{gaps}

### Fit score: {fit_score}%

Based on this analysis, provide:
1. Which resume version to use and why
2. The top 2-3 matched experiences or skills and how they translate to the job's responsibilities
3. For each gap, suggest how to address it (transferable skills, projects to highlight, or honest acknowledgment)
4. A 1-2 sentence suggested angle for a cover letter
5. Rate this listing as HIGH, MEDIUM, or LOW priority based on fit score and role alignment

Be direct and specific. Reference actual skills and experiences from the matched items.'''


def _format_prompt_input(listing_data: dict, match_data: dict) -> dict:
    # Format listing and match data into prompt template variables
    requirements_text = '\n'.join(
        f'- {r}' for r in listing_data.get('requirements', [])
    )
    matched_text = '\n'.join(
        f'- {req}: {evidence}'
        for req, evidence in match_data.get('matched_skills', {}).items()
    )
    gaps_text = '\n'.join(f'- {g}' for g in match_data.get('gaps', []))

    return {
        'title': listing_data.get('title', 'Unknown'),
        'company': listing_data.get('company', 'Unknown'),
        'location': listing_data.get('location', 'Unknown'),
        'work_mode': listing_data.get('work_mode', 'Unknown'),
        'requirements': requirements_text or 'None listed',
        'matched_skills': matched_text or 'No matches found',
        'gaps': gaps_text or 'No gaps identified',
        'fit_score': match_data.get('fit_score', 0),
    }


def generate_recommendation(
    listing_data: dict,
    match_data: dict,
    provider: Provider = Provider.GEMINI,
    model: str | None = None,
) -> str:
    '''
    Generate a resume emphasis recommendation using the LLM
    args:
        listing_data:   dict w/ title, company, location, work_mode, requirements
        match_data:     dict w/ fit_score, matched_skills, gaps
        provider:       LLM provider used
        model:          model identifier (provider default if None)
    returns:
        Recommendation text from the LLM
    '''
    provider_label = PROVIDER_LABELS.get(provider, str(provider))
    llm = get_llm(provider=provider, model=model, temperature=0.3)

    prompt = PromptTemplate(
        template=RECOMMENDATION_PROMPT,
        input_variables=[
            'title', 'company', 'location', 'work_mode',
            'requirements', 'matched_skills', 'gaps', 'fit_score',
        ],
    )

    chain = prompt | llm
    inputs = _format_prompt_input(listing_data, match_data)

    logger.info(
        f'[{provider_label}] Generating recommendation for '
        f'{listing_data.get("title")} at {listing_data.get("company")}'
    )

    response = chain.invoke(inputs)
    return response.content


def generate_recommendation_dual(
    listing_data: dict,
    match_data: dict,
    gemini_model: str | None = None,
    claude_model: str | None = None,
) -> dict[str, str]:
    '''
    Generate recommendations from both providers in parallel
    args:
        listing_data:   dict w/ title, company, location, work_mode, requirements
        match_data:     dict w/ fit_score, matched_skills, gaps
    returns:
        dict w/ 'gemini' and 'claude' keys, each a recommendation string or error message
    '''
    results = {}

    def _run(provider, model):
        try:
            return generate_recommendation(
                listing_data, match_data, provider=provider, model=model
            )
        except Exception as e:
            logger.error(f'[{PROVIDER_LABELS[provider]}] Recommendation failed: {e}')
            return f'Error ({PROVIDER_LABELS[provider]}): {e}'

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = {
            executor.submit(_run, Provider.GEMINI, gemini_model): 'gemini',
            executor.submit(_run, Provider.CLAUDE, claude_model): 'claude',
        }
        for future in concurrent.futures.as_completed(futures):
            results[futures[future]] = future.result()

    return results


def quick_recommendation(fit_score: float, gaps: list[str], requirements: list[str]) -> str:
    # Generate a quick recommendation without LLM (for when no API is available).
    if fit_score >= 80:
        priority = 'HIGH'
        summary = 'Strong fit'
    elif fit_score >= 60:
        priority = 'MEDIUM'
        summary = 'Decent fit, some gaps'
    elif fit_score >= 40:
        priority = 'LOW-MEDIUM'
        summary = 'Moderate fit, focus on transferable skills in cover letter'
    else:
        priority = 'LOW'
        summary = 'Significant gaps, consider if the role is worth applying'

    gap_text = ''
    if gaps:
        gap_text = f'\n\nKey gaps to address ({len(gaps)}):\n' + '\n'.join(
            f'  - {g}' for g in gaps[:5]
        )
        if len(gaps) > 5:
            gap_text += f'\n  ... and {len(gaps) - 5} more'

    return f'Priority: {priority}\n{summary}{gap_text}'
