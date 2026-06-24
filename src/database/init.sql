CREATE TABLE IF NOT EXISTS listings (
    id SERIAL PRIMARY KEY,
    url TEXT UNIQUE NOT NULL,
    job_id VARCHAR(100),
    title VARCHAR(255) NOT NULL,
    company VARCHAR(255) NOT NULL,
    salary_min NUMERIC,
    salary_max NUMERIC,
    location TEXT,
    work_mode VARCHAR(20) CHECK (work_mode IN ('remote', 'hybrid', 'onsite')),
    requirements TEXT[],
    preferred TEXT[],
    deadline DATE,
    raw_text TEXT,
    extracted_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS match_results (
    id SERIAL PRIMARY KEY,
    listing_id INTEGER REFERENCES listings(id) ON DELETE CASCADE,
    fit_score NUMERIC CHECK (fit_score >= 0 AND fit_score <= 100),
    matched_skills JSONB DEFAULT '{}',
    gaps TEXT[],
    recommendation TEXT,
    analyzed_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_listings_company ON listings(company);
CREATE INDEX IF NOT EXISTS idx_listings_work_mode ON listings(work_mode);
CREATE INDEX IF NOT EXISTS idx_listings_extracted_at ON listings(extracted_at DESC);
CREATE INDEX IF NOT EXISTS idx_match_results_listing_id ON match_results(listing_id);
CREATE INDEX IF NOT EXISTS idx_match_results_fit_score ON match_results(fit_score DESC);
