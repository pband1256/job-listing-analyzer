'''
Streamlit UI, provides a web interface for:
    - Submitting job listing URLs for analysis
    - Choosing LLM provider: Gemini (default, free), Claude or both
    - Side-by-side comparison when running both providers
    - Viewing extracted listing data and fit scores
    - Browsing all analyzed listings with filters
    - Managing the resume vector store
'''

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
import streamlit as st
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.scraper.scraper import scrape_url
from src.extractor.extract import extract_listing, extract_listing_dual
from src.extractor.schemas import JobListing, MatchResult
from src.database.connection import get_engine, get_session
from src.database.models import Base
from src.database.queries import (
    update_listing, get_all_listing, get_listing_ct,
    save_match, get_match, get_listing_with_match,
    del_listing, create_table,
)
from src.matcher.embedder import build_vector_store, query_resume
from src.matcher.scorer import score_listing
from src.matcher.recommender import (
    generate_recommendation, generate_recommendation_dual, quick_recommendation,
)
from src.llm_provider import (
    Provider, get_provider, validate_provider,
    PROVIDER_LABELS, DEFAULT_MODELS,
)

############# Page config ##############

st.set_page_config(
    page_title='Job Listing Analyzer',
    page_icon='🔍',
    layout='wide',
    initial_sidebar_state='expanded',
)

############## Custom CSS ##############

st.markdown('''
<style>
    .stMetric { border: 1px solid #e0e0e0; border-radius: 8px; padding: 12px; }
    .gap-item { color: #d32f2f; }
    .match-item { color: #2e7d32; }
    .partial-item { color: #f57c00; }
    div[data-testid='stExpander'] { border: 1px solid #e0e0e0; border-radius: 8px; }
    .provider-badge-gemini {
        background: #1a73e8; color: white; padding: 2px 10px;
        border-radius: 12px; font-size: 0.85em; font-weight: 600;
    }
    .provider-badge-claude {
        background: #d97706; color: white; padding: 2px 10px;
        border-radius: 12px; font-size: 0.85em; font-weight: 600;
    }
</style>
''', unsafe_allow_html=True)

############## Session state init ##############

if 'engine' not in st.session_state:
    try:
        st.session_state.engine = get_engine()
        create_table(st.session_state.engine)
    except Exception as e:
        st.session_state.engine = None
        st.session_state.db_error = str(e)

if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None

############# Sidebar #############

with st.sidebar:
    st.title('Configuration')

    # --- Provider selection ---
    st.subheader('LLM Provider')

    provider_mode = st.radio(
        'Analysis mode',
        ['Gemini (free)', 'Claude', 'Both (compare)'],
        index=0,
        help='Gemini uses Google\'s free API tier. Claude requires an Anthropic API key.',
    )

    # Show provider status
    for p in [Provider.GEMINI, Provider.CLAUDE]:
        ok, msg = validate_provider(p)
        icon = '✅' if ok else '❌'
        st.caption(f'{icon} {PROVIDER_LABELS[p]}: {msg}')

    # Model overrides (collapsed)
    with st.expander('Model overrides'):
        gemini_model = st.text_input(
            'Gemini', value=DEFAULT_MODELS[Provider.GEMINI]
        )
        claude_model = st.text_input(
            'Claude', value=DEFAULT_MODELS[Provider.CLAUDE]
        )

    st.divider()

    # --- Resume management ---
    st.subheader('Resume')
    resume_path = st.text_input('Resume PDF path', value='data/resume.pdf')

    col1, col2 = st.columns(2)
    with col1:
        if st.button('Load resume', use_container_width=True):
            with st.spinner('Embedding resume...'):
                try:
                    st.session_state.vectorstore = build_vector_store(
                        resume_path=resume_path, force_rebuild=True
                    )
                    st.success('Resume loaded')
                except FileNotFoundError:
                    st.error(f'Resume not found at {resume_path}')
                except Exception as e:
                    st.error(f'Error: {e}')
    with col2:
        if st.button('Load cached', use_container_width=True):
            try:
                st.session_state.vectorstore = build_vector_store(
                    resume_path=resume_path, force_rebuild=False
                )
                st.success('Cache loaded')
            except Exception as e:
                st.error(f'Error: {e}')

    resume_status = '✅ Loaded' if st.session_state.vectorstore else '❌ Not loaded'
    st.caption(f'Vector store: {resume_status}')

    st.divider()

    # --- Database status ---
    st.subheader('Database')
    if st.session_state.engine:
        try:
            session = get_session(st.session_state.engine)
            count = get_listing_ct(session)
            session.close()
            st.caption(f'✅ Connected: {count} listings stored')
        except Exception:
            st.caption('⚠️ Connected but query failed')
    else:
        st.caption(f'❌ Not connected: {st.session_state.get("db_error", "unknown error")}')


############# Helper: resolve provider mode #############

def _get_providers() -> list[Provider]:
    # Convert the radio selection into a list of providers to run
    if provider_mode == 'Claude':
        return [Provider.CLAUDE]
    elif provider_mode == 'Both':
        return [Provider.GEMINI, Provider.CLAUDE]
    return [Provider.GEMINI]


def _provider_badge(provider: Provider) -> str:
    # Return an HTML badge for a provider
    if provider == Provider.GEMINI:
        return '<span class="provider-badge-gemini">Gemini</span>'
    return '<span class="provider-badge-claude">Claude</span>'


############# Helper: display extraction results #############

def _display_listing(listing, extraction, label: str = ''):
    # Render extracted listing details
    if label:
        st.markdown(label, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Location', listing.location)
    c2.metric('Work mode', listing.work_mode.title())
    salary_str = 'Not listed'
    if listing.salary_min and listing.salary_max:
        salary_str = f'${listing.salary_min:,.0f}–${listing.salary_max:,.0f}'
    elif listing.salary_min:
        salary_str = f'${listing.salary_min:,.0f}+'
    c3.metric('Salary', salary_str)
    c4.metric('Confidence', f'{extraction.confidence:.0%}')

    if extraction.warnings:
        for w in extraction.warnings:
            st.warning(w)

    with st.expander(f'Requirements ({len(listing.requirements)})', expanded=False):
        for req in listing.requirements:
            st.write(f'• {req}')

    if listing.preferred:
        with st.expander(f'Preferred ({len(listing.preferred)})'):
            for pref in listing.preferred:
                st.write(f'• {pref}')


def _display_match(match_data: dict, recommendation: str, label: str = ''):
    # Render match results and recommendation
    if label:
        st.markdown(label, unsafe_allow_html=True)

    stats = match_data['stats']
    c1, c2, c3 = st.columns(3)
    c1.metric('Fit Score', f'{match_data["fit_score"]}%')
    c2.metric('Strong Matches', f'{stats["strong_matches"]}/{stats["total_requirements"]}')
    c3.metric('Gaps', str(stats['gaps']))

    with st.expander('✅ Matched Skills', expanded=False):
        for req, evidence in match_data['matched_skills'].items():
            st.markdown(f'**{req}**')
            st.caption(evidence)

    if match_data['gaps']:
        with st.expander('❌ Gaps', expanded=False):
            for gap in match_data['gaps']:
                st.markdown(f'• :red[{gap}]')

    with st.expander('⚠️ Recommendation', expanded=True):
        st.markdown(recommendation)


############# Main content #############

st.title('Job Listing Analyzer')
st.caption('Scrape → Extract → Match → Recommend')

tab1, tab2, tab3 = st.tabs(['Analyze Listing', 'Dashboard', 'Resume Search'])

############# Tab 1: Analyze listing #############

with tab1:
    url = st.text_input(
        'Job listing URL',
        placeholder='https://careers.example.com/job/12345',
    )

    col_analyze, col_options = st.columns([1, 2])
    with col_analyze:
        analyze_clicked = st.button('Analyze', type='primary', use_container_width=True)
    with col_options:
        use_playwright = st.checkbox('Force Playwright (JS pages)')
        skip_matching = st.checkbox('Skip resume matching')

    providers = _get_providers()
    is_dual = len(providers) == 2

    if analyze_clicked and url:
        # Step 1: Scrape (shared across providers)
        with st.status('Scraping listing...', expanded=True) as status:
            try:
                scrape_result = scrape_url(url, use_playwright=use_playwright)
                st.write(f'Scraped {len(scrape_result["raw_text"])} chars via {scrape_result["method"]}')
            except Exception as e:
                st.error(f'Scraping failed: {e}')
                st.stop()

            # Step 2: Extract
            status.update(label='Extracting structured data...')

            if is_dual:
                st.write('Running extraction with providers...')
                dual_results = extract_listing_dual(
                    scrape_result['raw_text'], url,
                    gemini_model=gemini_model, claude_model=claude_model,
                )
                # Validate results
                extractions = {}
                for key in ['gemini', 'claude']:
                    r = dual_results.get(key)
                    if isinstance(r, str):
                        st.warning(f'{key.title()}: {r}')
                    else:
                        extractions[key] = r
                        st.write(f'✅ {key.title()}: {r.listing.title} at {r.listing.company} ({r.confidence:.0%})')

                if not extractions:
                    st.error('Both providers failed extraction')
                    st.stop()
            else:
                provider = providers[0]
                model = gemini_model if provider == Provider.GEMINI else claude_model
                try:
                    result = extract_listing(
                        scrape_result['raw_text'], url,
                        provider=provider, model=model,
                    )
                    extractions = {'gemini' if provider == Provider.GEMINI else 'claude': result}
                    st.write(
                        f'✅ [{PROVIDER_LABELS[provider]}] {result.listing.title} '
                        f'at {result.listing.company} ({result.confidence:.0%})'
                    )
                except Exception as e:
                    st.error(f'❌ Extraction failed: {e}')
                    st.stop()

            # Step 3: Save first successful extraction to database
            listing_id = None
            primary_key = 'gemini' if 'gemini' in extractions else list(extractions.keys())[0]
            primary_extraction = extractions[primary_key]

            if st.session_state.engine:
                status.update(label='Saving to database...')
                try:
                    session = get_session(st.session_state.engine)
                    db_listing = update_listing(session, primary_extraction.listing)
                    listing_id = db_listing.id
                    st.write(f'✅ Saved (listing ID: {listing_id})')
                    session.close()
                except Exception as e:
                    st.warning(f'Database save failed: {e}')

            status.update(label='Analysis complete', state='complete')

        # Display extraction results
        st.divider()

        if is_dual and len(extractions) == 2:
            st.subheader(f'{primary_extraction.listing.title} — {primary_extraction.listing.company}')
            col_g, col_c = st.columns(2)
            with col_g:
                _display_listing(
                    extractions['gemini'].listing,
                    extractions['gemini'],
                    label=f'#### {_provider_badge(Provider.GEMINI)} Extraction',
                )
            with col_c:
                _display_listing(
                    extractions['claude'].listing,
                    extractions['claude'],
                    label=f'#### {_provider_badge(Provider.CLAUDE)} Extraction',
                )
        else:
            ext = primary_extraction
            badge = _provider_badge(Provider.GEMINI if primary_key == 'gemini' else Provider.CLAUDE)
            st.subheader(f'{ext.listing.title} — {ext.listing.company}')
            st.markdown(f'Extracted by {badge}', unsafe_allow_html=True)
            _display_listing(ext.listing, ext)

        # Step 4: Match against resume
        if not skip_matching and st.session_state.vectorstore:
            st.divider()
            st.subheader('Match Analysis')

            # Scoring uses the vector store but recommendations come from each LLM separately
            # Use primary extraction for requirements
            listing = primary_extraction.listing

            with st.spinner('Scoring requirements against resume...'):
                match_data = score_listing(
                    listing.requirements,
                    listing.preferred,
                    st.session_state.vectorstore,
                )

            listing_dict = {
                'title': listing.title,
                'company': listing.company,
                'location': listing.location,
                'work_mode': listing.work_mode,
                'requirements': listing.requirements,
            }

            # Generate recommendations
            with st.spinner('Generating recommendations...'):
                if is_dual:
                    try:
                        recs = generate_recommendation_dual(
                            listing_dict, match_data,
                            gemini_model=gemini_model,
                            claude_model=claude_model,
                        )
                    except Exception as e:
                        recs = {
                            'gemini': quick_recommendation(
                                match_data['fit_score'], match_data['gaps'], listing.requirements
                            ),
                            'claude': f'Error: {e}',
                        }
                else:
                    provider = providers[0]
                    model = gemini_model if provider == Provider.GEMINI else claude_model
                    try:
                        rec_text = generate_recommendation(
                            listing_dict, match_data,
                            provider=provider, model=model,
                        )
                    except Exception:
                        rec_text = quick_recommendation(
                            match_data['fit_score'], match_data['gaps'], listing.requirements
                        )
                    key = 'gemini' if provider == Provider.GEMINI else 'claude'
                    recs = {key: rec_text}

            # Display match results
            if is_dual and len(recs) == 2:
                col_g, col_c = st.columns(2)
                with col_g:
                    _display_match(
                        match_data, recs.get('gemini', 'N/A'),
                        label=f'#### {_provider_badge(Provider.GEMINI)} Analysis',
                    )
                with col_c:
                    _display_match(
                        match_data, recs.get('claude', 'N/A'),
                        label=f'#### {_provider_badge(Provider.CLAUDE)} Analysis',
                    )
            else:
                key = list(recs.keys())[0]
                badge = _provider_badge(
                    Provider.GEMINI if key == 'gemini' else Provider.CLAUDE
                )
                _display_match(
                    match_data, recs[key],
                    label=f'Recommendation by {badge}',
                )

            # Save match to database (use primary provider's recommendation)
            if listing_id and st.session_state.engine:
                primary_rec = recs.get(primary_key, list(recs.values())[0])
                session = get_session(st.session_state.engine)
                save_match(session, MatchResult(
                    listing_id=listing_id,
                    fit_score=match_data['fit_score'],
                    matched_skills=match_data['matched_skills'],
                    gaps=match_data['gaps'],
                    recommendation=primary_rec,
                ))
                session.close()

############# Tab 2: Dashboard #############

with tab2:
    if not st.session_state.engine:
        st.info('Connect to database to view the dashboard')
    else:
        st.subheader('All Analyzed Listings')

        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            filter_company = st.text_input('Company')
        with col_f2:
            filter_mode = st.selectbox('Work mode', ['All', 'remote', 'hybrid', 'onsite'])
        with col_f3:
            filter_salary = st.number_input('Min. salary ($)', value=0, step=10000)

        try:
            session = get_session(st.session_state.engine)
            listings = get_all_listing(
                session,
                company=filter_company or None,
                work_mode=filter_mode if filter_mode != 'All' else None,
                min_salary=filter_salary if filter_salary > 0 else None,
            )

            if not listings:
                st.info('No listings found')
            else:
                rows = []
                for l in listings:
                    match = get_match(session, l.id)
                    rows.append({
                        'ID': l.id,
                        'Title': l.title,
                        'Company': l.company,
                        'Location': l.location,
                        'Mode': l.work_mode,
                        'Salary': f'${l.salary_max:,.0f}' if l.salary_max else '-',
                        'Fit score': f'{float(match.fit_score):.0f}%' if match else '-',
                        'Gaps': len(match.gaps) if match and match.gaps else 0,
                        'Date': l.extracted_at.strftime('%Y-%m-%d') if l.extracted_at else '-',
                    })

                st.dataframe(rows, use_container_width=True, hide_index=True)

                selected_id = st.selectbox(
                    'View details for listing ID',
                    options=[r['ID'] for r in rows],
                    format_func=lambda x: f'#{x} — {next(r["Title"] for r in rows if r["ID"] == x)}',
                )

                if selected_id:
                    from src.database.queries import get_listing_by_id
                    detail = get_listing_by_id(session, selected_id)
                    match = get_match(session, selected_id)

                    if detail:
                        st.markdown(f'### {detail.title} — {detail.company}')
                        st.markdown(f'[View original listing]({detail.url})')

                        if match:
                            st.metric('Fit score', f'{float(match.fit_score):.0f}%')
                            if match.recommendation:
                                with st.expander('Recommendation'):
                                    st.markdown(match.recommendation)

                    if st.button(f'Delete listing #{selected_id}'):
                        del_listing(session, selected_id)
                        st.rerun()

            session.close()
        except Exception as e:
            st.error(f'Database error: {e}')

############# Tab 3: Resume Search #############

with tab3:
    st.subheader('Resume Search')
    st.caption('Query the embedded resume to see what matches for any skill or requirement.')

    if not st.session_state.vectorstore:
        st.info('Load resume first')
    else:
        search_query = st.text_input(
            'Search query', placeholder='e.g., deep learning, HPC, etc.'
        )

        if search_query:
            results = query_resume(st.session_state.vectorstore, search_query, k=5)
            for i, r in enumerate(results):
                score_pct = max(0, (2 - r['score']) / 2 * 100)
                st.markdown(f'Result {i+1} - Similarity: {score_pct:.0f}%')
                st.text(r['text'])
                st.divider()
