-- Canonical storage. Raw evidence tables are append-only and enforced by triggers.
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  stage TEXT NOT NULL,
  synthetic INTEGER NOT NULL,             -- 1 if the dataset or the provider is synthetic
  manifest_json TEXT NOT NULL,            -- immutable, see trigger
  manifest_sha256 TEXT NOT NULL,
  dataset_sha256 TEXT NOT NULL,
  scheduler_seed INTEGER NOT NULL,
  created_at TEXT NOT NULL,               -- UTC ISO 8601
  status TEXT NOT NULL,
  control TEXT NOT NULL DEFAULT 'run'     -- requested by operator: run | pause | cancel
);
CREATE TABLE IF NOT EXISTS run_models (
  run_id TEXT NOT NULL REFERENCES runs(id),
  model TEXT NOT NULL,
  position INTEGER NOT NULL,
  metadata_json TEXT NOT NULL,            -- operator-declared (family, params, licence, evidence)
  PRIMARY KEY (run_id, model)
);
CREATE TABLE IF NOT EXISTS environments ( -- one row per preflight; first per run/model is baseline
  id INTEGER PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES runs(id),
  model TEXT NOT NULL,
  observed_at TEXT NOT NULL,
  fingerprint TEXT NOT NULL,
  info_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS items (        -- snapshot, so resume/export never re-read the file
  run_id TEXT NOT NULL REFERENCES runs(id),
  item_id TEXT NOT NULL,
  item_group TEXT NOT NULL,
  category TEXT NOT NULL,
  difficulty TEXT NOT NULL,
  origin_language TEXT NOT NULL,
  source_kind TEXT NOT NULL,
  item_json TEXT NOT NULL,
  PRIMARY KEY (run_id, item_id)
);
CREATE TABLE IF NOT EXISTS trials (
  id INTEGER PRIMARY KEY,
  run_id TEXT NOT NULL,
  model TEXT NOT NULL,
  item_id TEXT NOT NULL,
  language TEXT NOT NULL,
  repeat INTEGER NOT NULL,
  position INTEGER NOT NULL,              -- order in the shuffled schedule
  seed INTEGER NOT NULL,
  request_json TEXT NOT NULL,             -- exact payload
  state TEXT NOT NULL DEFAULT 'pending',
  UNIQUE (run_id, model, item_id, language, repeat),
  UNIQUE (run_id, position),
  FOREIGN KEY (run_id, item_id) REFERENCES items(run_id, item_id),
  FOREIGN KEY (run_id, model) REFERENCES run_models(run_id, model)
);
CREATE INDEX IF NOT EXISTS trials_state ON trials(run_id, state, position);
CREATE TABLE IF NOT EXISTS attempts (     -- inserted before the request is sent
  id INTEGER PRIMARY KEY,
  trial_id INTEGER NOT NULL REFERENCES trials(id),
  attempt_no INTEGER NOT NULL,            -- one-based
  environment_id INTEGER REFERENCES environments(id),
  started_at TEXT NOT NULL,
  in_flight INTEGER NOT NULL,             -- concurrent requests including this one, at start
  UNIQUE (trial_id, attempt_no)
);
CREATE TABLE IF NOT EXISTS attempt_results ( -- exactly one per attempt once it ends
  attempt_id INTEGER PRIMARY KEY REFERENCES attempts(id),
  outcome TEXT NOT NULL,
  ended_at TEXT NOT NULL,
  content TEXT, reasoning TEXT, finish_reason TEXT,
  input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER, reasoning_tokens INTEGER,
  latency_s REAL, ttft_s REAL, generation_s REAL,
  response_model TEXT, backend_stats_json TEXT,
  raw_response_zlib BLOB,                 -- zlib of the verbatim UTF-8 text; SSE is very repetitive
  http_status INTEGER, error_type TEXT, error_message TEXT
);
CREATE TABLE IF NOT EXISTS grades (       -- latest id per trial is current; old ones are kept
  id INTEGER PRIMARY KEY,
  trial_id INTEGER NOT NULL REFERENCES trials(id),
  attempt_id INTEGER NOT NULL REFERENCES attempts(id),
  scorer_version TEXT NOT NULL,
  graded_at TEXT NOT NULL,
  correctness TEXT NOT NULL, generation_status TEXT NOT NULL, format_status TEXT NOT NULL,
  language_status TEXT NOT NULL, language_detail_json TEXT NOT NULL,
  parsed_answer TEXT, reason TEXT NOT NULL, needs_review INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS grades_trial ON grades(trial_id, id);
CREATE TABLE IF NOT EXISTS reviews (      -- human adjudication; never edits a grade
  id INTEGER PRIMARY KEY,
  trial_id INTEGER NOT NULL REFERENCES trials(id),
  grade_id INTEGER NOT NULL REFERENCES grades(id),
  reviewed_at TEXT NOT NULL,
  reviewer TEXT NOT NULL,
  decision TEXT NOT NULL CHECK (decision IN ('correct','incorrect','unresolved')),
  reason TEXT NOT NULL,
  scorer_version TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reviews_trial ON reviews(trial_id, id);
CREATE TABLE IF NOT EXISTS run_events (   -- audit trail: start, pause, resume, halt, warmup...
  id INTEGER PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES runs(id),
  at TEXT NOT NULL,
  kind TEXT NOT NULL,
  detail_json TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS runs_immutable BEFORE UPDATE OF
  id, stage, synthetic, manifest_json, manifest_sha256, dataset_sha256, scheduler_seed, created_at
  ON runs BEGIN SELECT RAISE(ABORT, 'run manifest is immutable'); END;
CREATE TRIGGER IF NOT EXISTS trials_immutable BEFORE UPDATE OF
  id, run_id, model, item_id, language, repeat, position, seed, request_json
  ON trials BEGIN SELECT RAISE(ABORT, 'trial definition is immutable'); END;
CREATE TRIGGER IF NOT EXISTS trials_completed_final BEFORE UPDATE OF state ON trials
  WHEN OLD.state = 'completed' BEGIN SELECT RAISE(ABORT, 'completed trial is final'); END;
CREATE TRIGGER IF NOT EXISTS attempts_no_update BEFORE UPDATE ON attempts
  BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS attempts_no_delete BEFORE DELETE ON attempts
  BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS results_no_update BEFORE UPDATE ON attempt_results
  BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS results_no_delete BEFORE DELETE ON attempt_results
  BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS grades_no_update BEFORE UPDATE ON grades
  BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS grades_no_delete BEFORE DELETE ON grades
  BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS reviews_no_update BEFORE UPDATE ON reviews
  BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS reviews_no_delete BEFORE DELETE ON reviews
  BEGIN SELECT RAISE(ABORT, 'append-only'); END;
