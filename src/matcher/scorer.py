'''
Semantic matching and fit score calculation
Compares each job requirement against resume chunks then computes an overall fit score
'''

from langchain_community.vectorstores import Chroma
from loguru import logger


# Similarity thresholds: lower distance = more similar (L2 metric)
STRONG_MATCH_THRESHOLD = 0.8    # Distance below this = strong match
PARTIAL_MATCH_THRESHOLD = 1.2   # Distance below this = partial match
# NO_MATCH_THRESHOLD = 1.5        # Distance above this = gap


def score_listing(
    requirements: list[str],
    preferred: list[str],
    vectorstore: Chroma,
    k: int = 3,
) -> dict:
    '''
    Score how well a resume matches a job listing's requirements
    args:
        requirements:   required qualifications from the listing
        preferred:      nice-to-have qualifications
        vectorstore:    ChromaDB vector store with embedded resume
        k:              number of similar chunks to retrieve per requirement
    returns:
        dict w/ fit_score, matched_skills, gaps, and details
    '''
    matched_skills = {}
    gaps = []
    requirement_scores = []
    preferred_scores = []

    # Score required qualifications (weighted more)
    for req in requirements:
        result = _score_single_requirement(req, vectorstore, k)
        requirement_scores.append(result)

        if result['match_level'] == 'strong':
            matched_skills[req] = result['best_evidence']
        elif result['match_level'] == 'partial':
            matched_skills[req] = f'[Partial] {result["best_evidence"]}'
        else:
            gaps.append(req)

    # Score preferred qualifications (weighted less)
    for pref in preferred:
        result = _score_single_requirement(pref, vectorstore, k)
        preferred_scores.append(result)

        if result['match_level'] in ('strong', 'partial'):
            matched_skills[f'[Preferred] {pref}'] = result['best_evidence']

    # Calculate fit score
    fit_score = _calculate_fit_score(requirement_scores, preferred_scores)

    return {
        'fit_score': round(fit_score, 1),
        'matched_skills': matched_skills,
        'gaps': gaps,
        'requirement_details': requirement_scores,
        'preferred_details': preferred_scores,
        'stats': {
            'total_requirements': len(requirements),
            'strong_matches': sum(1 for r in requirement_scores if r['match_level'] == 'strong'),
            'partial_matches': sum(1 for r in requirement_scores if r['match_level'] == 'partial'),
            'gaps': len(gaps),
            'preferred_matched': sum(
                1 for p in preferred_scores if p['match_level'] in ('strong', 'partial')
            ),
            'total_preferred': len(preferred),
        },
    }


def _score_single_requirement(
    requirement: str,
    vectorstore: Chroma,
    k: int = 3,
) -> dict:
    # Score a single requirement against the resume
    results = vectorstore.similarity_search_with_score(requirement, k=k)

    if not results:
        return {
            'requirement': requirement,
            'match_level': 'none',
            'best_score': float('inf'),
            'best_evidence': '',
        }

    # Get the best (lowest distance) match
    best_doc, best_distance = results[0]
    best_distance = float(best_distance)

    # Determine match level
    if best_distance < STRONG_MATCH_THRESHOLD:
        match_level = 'strong'
    elif best_distance < PARTIAL_MATCH_THRESHOLD:
        match_level = 'partial'
    else:
        match_level = 'none'

    # Truncate evidence for readability
    evidence = best_doc.page_content.strip()
    if len(evidence) > 200:
        evidence = evidence[:200] + '...'

    return {
        'requirement': requirement,
        'match_level': match_level,
        'best_score': best_distance,
        'best_evidence': evidence,
        'all_scores': [float(score) for _, score in results],
    }


def _calculate_fit_score(
    requirement_scores: list[dict],
    preferred_scores: list[dict],
) -> float:
    '''
    Calculate overall fit score (0-100), weighted:
        - Required:     80% of total score
        - Preferred:    20% of total score
        - Strong match = 1.0, Partial = 0.5, None = 0.0
    '''
    if not requirement_scores and not preferred_scores:
        return 0.0

    # Score required qualifications
    req_points = 0.0
    for r in requirement_scores:
        if r['match_level'] == 'strong':
            req_points += 1.0
        elif r['match_level'] == 'partial':
            req_points += 0.5

    req_score = (req_points / len(requirement_scores) * 100) if requirement_scores else 0

    # Score preferred qualifications
    pref_points = 0.0
    for p in preferred_scores:
        if p['match_level'] == 'strong':
            pref_points += 1.0
        elif p['match_level'] == 'partial':
            pref_points += 0.5

    pref_score = (pref_points / len(preferred_scores) * 100) if preferred_scores else 0

    # Weighted combination
    if preferred_scores:
        return req_score * 0.8 + pref_score * 0.2
    else:
        return req_score  # No preferred quals to factor in
