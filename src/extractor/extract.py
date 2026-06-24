'''
LLM-based structured extraction using LangChain
Supports Gemini (free) and Claude as extraction backends. Can run both in parallel for comparison
Probably adding more providers later
'''

import json
import os
import concurrent.futures
from datetime import datetime, timezone
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from loguru import logger
from src.extractor.schemas import JobListing, ExtractionResult
from src.llm_provider import Provider, get_llm, DEFAULT_MODELS, PROVIDER_LABELS

EXTRACTION_PROMPT = '''
You are a precise job listing data extractor. Given the raw text of a job posting, extract structured information into the specified JSON format

Rules:
- Extract **only** information explicitly stated in the listing text
- For salary, convert to annual USD. If hourly, multiply by 2080. If stated as a range, populate both min and max
- For `work_mode`, infer from context:
    + If the listing says 'remote', 'work from home', 'virtual', etc. or anything similar, use 'remote'
    + If the listing says 'hybrid', 'flexible', etc. or anything similar, use 'hybrid'
    + If the listing says 'onsite', mentions working in an office or anything similar, use 'onsite'
- For `requirements` vs `preferred`: 
    + Items under 'required', 'must have', 'minimum qualifications' or anything similar go in `requirements`
    + Items under 'preferred', 'nice to have', 'bonus', 'desired' or anything similar go in `preferred`
- Each requirement/qualification should be a single & concise item (one per entry)
- If a field is not present in the listing, use `null`
- For deadline, use `YYYY-MM-DD` format if a date is found.
- For `job_id`, look for patterns like 'Job ID', 'Req ID', 'Requisition', 'JR-', 'R-', etc.

{format_instructions}

--- RAW LISTING TEXT ---
{text}
--- END TEXT ---

Extract the structured data now. Return only valid JSON
'''

def create_extraction_chain(
    provider: Provider = Provider.GEMINI,
    model: str | None = None,
    temperature: float = 0.0,
    ):
    '''
    LangChain extraction chain: prompt -> LLM -> Pydantic parser
    args:
        provider:       which LLM provider to use
        model:          model identifier (uses provider default if None)
        temperature:    LLM temperature (0 for deterministic extraction)
    returns:
        tuple:          (runable chain, parser)
    '''
    llm = get_llm(provider=provider, model=model, temperature=temperature)
    parser = PydanticOutputParser(pydantic_object=JobListing)
    prompt = PromptTemplate(
        template=EXTRACTION_PROMPT,
        input_variables=['text'],
        partial_variables={'format_instructions': parser.get_format_instructions()},
    )
    chain = prompt | llm | parser
    return chain, parser


def extract_listing(
    raw_text: str,
    url: str,
    provider: Provider = Provider.GEMINI,
    model: str | None = None,
) -> ExtractionResult:
    '''
    Extract structured job listing data from raw text using LLM
    args:
        raw_text:           scraped text content of the job listing
        url:                original listing URL
        provider:           LLM provider to use
        model:              model identifier (provider default if None)
    returns:
        ExtractionResult:   dict(parsed listing, confidence, and warnings)
    '''
    warnings = []
    provider_label = PROVIDER_LABELS.get(provider, str(provider))

    if len(raw_text) < 50:
        raise ValueError(f'Raw text too short to extract: {len(raw_text)} chars')

    # Truncate very long listings to stay within context window
    max_chars = 15000
    original_len = len(raw_text)
    if original_len > max_chars:
        logger.warning(f'Truncating listing text from {original_len} to {max_chars} chars')
        raw_text = raw_text[:max_chars]
        warnings.append(f'Listing truncated, possible context loss')

    chain, parser = create_extraction_chain(provider=provider, model=model)
    logger.info(f'[{provider_label}] Extracting listing data from {url}')
    try:
        listing = chain.invoke({'text': raw_text})
    except Exception as e:
        logger.error(f'[{provider_label}] Extraction failed: {e}')
        # Fallback to direct API call
        listing = _fallback_extraction(raw_text, url, provider, model)
        warnings.append(f'Used fallback extraction ({provider_label})')

    listing.url = url
    listing.raw_text = raw_text
    listing.extracted_at = datetime.now(timezone.utc)

    # Confidence based on field completeness
    confidence = _compute_confidence(listing)
    if confidence < 0.5:
        warnings.append(f'[{provider_label}] Low extraction confidence, results should be checked manually')

    return ExtractionResult(
        listing=listing,
        confidence=confidence,
        warnings=warnings,
    )


def extract_listing_dual(
    raw_text: str, url: str,
    gemini_model: str | None = None,
    claude_model: str | None = None,
) -> dict[str, ExtractionResult | str]:
    '''
    Extract structured job listing data from raw text using two LLMs in parallel and return both results
    args:
        raw_text:           scraped text content of the job listing
        url:                original listing URL
        gemini_model:       Gemini model override
        claude_model:       Claude model override
    returns:
        ExtractionResult:   dict('gemini' / 'claude': ExtractionResult on success / error on failure)
    '''
    results = {}

    def _run_provider(provider, model):
        try:
            return extract_listing(raw_text, url, provider=provider, model=model)
        except Exception as e:
            logger.error(f'[{PROVIDER_LABELS[provider]}] Extraction failed: {e}')
            return f'[{PROVIDER_LABELS[provider]}] Error: {e}'

    # Run both providers in parallel, returns in the order each finished in
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = {
            executor.submit(_run_provider, Provider.GEMINI, gemini_model): 'gemini',
            executor.submit(_run_provider, Provider.CLAUDE, claude_model): 'claude',
        }
        for future in concurrent.futures.as_completed(futures):
            provider_key = futures[future]
            results[provider_key] = future.result()

    return results


def _fallback_extraction(
    raw_text: str,
    url: str,
    provider: Provider = Provider.GEMINI,
    model: str | None = None,
) -> JobListing:

    # Fallback extraction using direct API call if LangChain parsing fails
    fallback_prompt = f'''Extract structured job listing data from this text. Return **only** a JSON object with these fields:
        - title         (string)
        - company       (string)
        - salary_min    (number / NaN)
        - salary_max    (number / NaN)
        - location      (string)
        - work_mode     ('remote', 'hybrid', or 'onsite')
        - requirements  ([list of strings])
        - preferred     ([list of strings])
        - deadline      (string: YYYY-MM-DD / None)
        - job_id        (string / None)
    Text: {raw_text[:12000]}'''

    llm = get_llm(provider=provider, model=model, temperature=0.0)
    response = llm.invoke(fallback_prompt)
    response_text = response.content

    # Parse JSON from response (handle markdown code blocks)
    if '```json' in response_text:
        response_text = response_text.split('```json')[1].split('```')[0]
    elif '```' in response_text:
        response_text = response_text.split('```')[1].split('```')[0]
    data = json.loads(response_text.strip())
    data['url'] = url
    data['raw_text'] = raw_text
    data['extracted_at'] = datetime.now(timezone.utc).isoformat()

    return JobListing(**data)


def _compute_confidence(listing: JobListing) -> float:
    # Confidence score based on completeness i.e. how many fields were extracted
    score = 0.0
    total = 0.0
    req_weight = 0.2

    # Importance weighting for each field
    for field, weight in [
        ('title', 0.2), ('company', 0.2), ('location', 0.1), ('work_mode', 0.2),
    ]:
        total += weight
        if getattr(listing, field, None):
            score += weight

    total += req_weight
    if listing.requirements and len(listing.requirements) >= 2:
        score += req_weight

    for field, weight in [
        ('salary_min', 0.05), ('salary_max', 0.05),
        ('preferred', 0.05), ('job_id', 0.025), ('deadline', 0.025),
    ]:
        total += weight
        val = getattr(listing, field, None)
        if val is not None and val != [] and val != '':
            score += weight

    return round(score / total, 3) if total > 0 else 0


if __name__ == '__main__':
    import sys
    from src.scraper import scrape_url

    if len(sys.argv) < 2:
        print('Syntax: python -m src.extractor.extract <url> [gemini | claude | both]')
        sys.exit(1)

    url = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else 'gemini'

    scrape_result = scrape_url(url)

    if mode == 'both':
        results = extract_listing_dual(scrape_result['raw_text'], url)
        for provider_key, result in results.items():
            print(f'\n{"="*60}')
            print(f'  {provider_key.upper()}')
            print(f'{"="*60}')
            if isinstance(result, str):
                print(f'  Error: {result}')
            else:
                print(f'  Title:      {result.listing.title}')
                print(f'  Company:    {result.listing.company}')
                print(f'  Confidence: {result.confidence:.1%}')
    else:
        if mode == 'claude':
            provider = Provider.CLAUDE
        elif mode == 'gemini':
            provider = Provider.GEMINI
        else:
            provider = Provider.GEMINI
        result = extract_listing(scrape_result['raw_text'], url, provider=provider)
        print(f'\nTitle:    {result.listing.title}')
        print(f'Company:  {result.listing.company}')
        print(f'Location: {result.listing.location} ({result.listing.work_mode})')
        print(f'Confidence: {result.confidence:.1%}')
