#!/usr/bin/env python3
'''
CLI tool for quick job listing analysis
Syntax:
    python -m src.cli <url> [--provider gemini|claude|both] [--skip-match]
    python -m src.cli --file data/sample_listings/gm_ai_ml_data_scientist.html
'''

import argparse
import sys
import json
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.scraper import scrape_url
from src.extractor.extract import extract_listing, extract_listing_dual
from src.extractor.schemas import MatchResult
from src.llm_provider import Provider, PROVIDER_LABELS, validate_provider
from src.matcher.embedder import build_vector_store
from src.matcher.scorer import score_listing
from src.matcher.recommender import generate_recommendation, quick_recommendation


def main():
    parser = argparse.ArgumentParser(description='Analyze a job listing URL')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("url", nargs="?", help="Job listing URL to analyze")
    parser.add_argument(
        '--provider', '-p',
        choices=['gemini', 'claude', 'both'],
        default='gemini',
        help='LLM provider (default: gemini)',
    )
    parser.add_argument(
        '--resume', '-r',
        default='data/resume.pdf',
        help='Path to resume PDF',
    )
    parser.add_argument(
        '--skip-match',
        action='store_true',
        help='Skip resume matching step',
    )
    parser.add_argument(
        '--playwright',
        action='store_true',
        help='Use Playwright for JS-rendered pages',
    )
    args = parser.parse_args()

    # Validate provider(s)
    if args.provider == 'both':
        providers = [Provider.GEMINI, Provider.CLAUDE]
    else:
        providers = [Provider(args.provider)]

    for p in providers:
        ok, msg = validate_provider(p)
        if not ok:
            print(f'❌ {msg}')
            sys.exit(1)

    # Step 1: Scrape
    print(f'\n🔍 Scraping {args.url}...')
    scrape_result = scrape_url(args.url, use_playwright=args.playwright)
    print(f'   ✅ {len(scrape_result['raw_text'])} chars via {scrape_result['method']}')

    # Step 2: Extract
    if args.provider == 'both':
        print('\n📋 Extracting with both providers...')
        results = extract_listing_dual(scrape_result['raw_text'], args.url)
        for key, result in results.items():
            print(f'\n{'─'*50}')
            label = PROVIDER_LABELS[Provider.GEMINI if key == 'gemini' else Provider.CLAUDE]
            if isinstance(result, str):
                print(f'   ❌ [{label}] {result}')
            else:
                _print_extraction(result, label)
    else:
        provider = providers[0]
        label = PROVIDER_LABELS[provider]
        print(f'\n📋 Extracting with {label}...')
        result = extract_listing(scrape_result['raw_text'], args.url, provider=provider)
        _print_extraction(result, label)

        # Step 3: Match (single provider only for CLI)
        if not args.skip_match:
            print(f'\n📊 Matching against resume...')
            try:
                vectorstore = build_vector_store(resume_path=args.resume, force_rebuild=False)
                match_data = score_listing(
                    result.listing.requirements,
                    result.listing.preferred,
                    vectorstore,
                )
                _print_match(match_data)

                # Generate recommendation
                try:
                    rec = generate_recommendation(
                        listing_data={
                            'title': result.listing.title,
                            'company': result.listing.company,
                            'location': result.listing.location,
                            'work_mode': result.listing.work_mode,
                            'requirements': result.listing.requirements,
                        },
                        match_data=match_data,
                        provider=provider,
                    )
                except Exception:
                    rec = quick_recommendation(
                        match_data['fit_score'], match_data['gaps'], result.listing.requirements
                    )
                print(f'\n💡 Recommendation ({label}):')
                print(rec)

            except FileNotFoundError:
                print(f'   ⚠️ Resume not found at {args.resume} — skipping match')


def _print_extraction(result, label: str):
    listing = result.listing
    print(f'   [{label}]')
    print(f'   Title:      {listing.title}')
    print(f'   Company:    {listing.company}')
    print(f'   Location:   {listing.location} ({listing.work_mode})')
    salary = 'Not listed'
    if listing.salary_min and listing.salary_max:
        salary = f'${listing.salary_min:,.0f}–${listing.salary_max:,.0f}'
    print(f'   Salary:     {salary}')
    print(f'   Job ID:     {listing.job_id or 'N/A'}')
    print(f'   Reqs:       {len(listing.requirements)} items')
    print(f'   Preferred:  {len(listing.preferred)} items')
    print(f'   Confidence: {result.confidence:.0%}')
    if result.warnings:
        for w in result.warnings:
            print(f'   ⚠️  {w}')


def _print_match(match_data: dict):
    stats = match_data['stats']
    print(f'   Fit Score:      {match_data['fit_score']}%')
    print(f'   Strong matches: {stats['strong_matches']}/{stats['total_requirements']}')
    print(f'   Partial:        {stats['partial_matches']}')
    print(f'   Gaps:           {stats['gaps']}')
    if match_data['gaps']:
        print(f'\n   Gaps:')
        for gap in match_data['gaps']:
            print(f'     ❌ {gap}')


if __name__ == '__main__':
    main()
