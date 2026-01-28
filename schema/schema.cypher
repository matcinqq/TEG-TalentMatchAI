// ============================================================================
// TalentMatch Graph Schema (MVP+)
// Neo4j 5.x
// Paste into Neo4j Browser and run.
// ============================================================================

// ----------------------------------------------------------------------------
// 1) CONSTRAINTS (uniqueness / keys) — critical for incremental updates
// ----------------------------------------------------------------------------

// ---- Person ----
CREATE CONSTRAINT person_id_unique IF NOT EXISTS
FOR (p:Person)
REQUIRE p.person_id IS UNIQUE;

// Optional (if you store email and want it unique too)
// CREATE CONSTRAINT person_email_unique IF NOT EXISTS
// FOR (p:Person)
// REQUIRE p.email IS UNIQUE;

// ---- Skill ----
// Normalized skill name is your canonical key, e.g. "python", "react", "aws"
CREATE CONSTRAINT skill_name_norm_unique IF NOT EXISTS
FOR (s:Skill)
REQUIRE s.name_norm IS UNIQUE;

// ---- Project ----
CREATE CONSTRAINT project_id_unique IF NOT EXISTS
FOR (p:Project)
REQUIRE p.project_id IS UNIQUE;

// ---- RFP ----
CREATE CONSTRAINT rfp_id_unique IF NOT EXISTS
FOR (r:RFP)
REQUIRE r.rfp_id IS UNIQUE;

// ---- Requirement (optional but recommended for richer RFP modeling) ----
CREATE CONSTRAINT requirement_id_unique IF NOT EXISTS
FOR (req:Requirement)
REQUIRE req.req_id IS UNIQUE;

// ---- Certification (optional) ----
CREATE CONSTRAINT cert_name_norm_unique IF NOT EXISTS
FOR (c:Certification)
REQUIRE c.name_norm IS UNIQUE;

// ---- Language (optional) ----
CREATE CONSTRAINT language_name_norm_unique IF NOT EXISTS
FOR (l:Language)
REQUIRE l.name_norm IS UNIQUE;

// ----------------------------------------------------------------------------
// 2) INDEXES (performance for BI queries)
// ----------------------------------------------------------------------------

// ---- Person filters ----
CREATE INDEX person_name IF NOT EXISTS
FOR (p:Person) ON (p.name);

CREATE INDEX person_seniority IF NOT EXISTS
FOR (p:Person) ON (p.seniority);

CREATE INDEX person_location IF NOT EXISTS
FOR (p:Person) ON (p.location);

CREATE INDEX person_rate_min IF NOT EXISTS
FOR (p:Person) ON (p.rate_min);

CREATE INDEX person_rate_max IF NOT EXISTS
FOR (p:Person) ON (p.rate_max);

// ---- Project filters ----
CREATE INDEX project_domain IF NOT EXISTS
FOR (p:Project) ON (p.domain);

CREATE INDEX project_client IF NOT EXISTS
FOR (p:Project) ON (p.client);

// ---- RFP filters ----
CREATE INDEX rfp_client IF NOT EXISTS
FOR (r:RFP) ON (r.client);

CREATE INDEX rfp_created_at IF NOT EXISTS
FOR (r:RFP) ON (r.created_at);

CREATE INDEX rfp_start_date IF NOT EXISTS
FOR (r:RFP) ON (r.start_date);

CREATE INDEX rfp_end_date IF NOT EXISTS
FOR (r:RFP) ON (r.end_date);

// ---- Skill lookup ----
CREATE INDEX skill_name_raw IF NOT EXISTS
FOR (s:Skill) ON (s.name_raw);

CREATE INDEX skill_category IF NOT EXISTS
FOR (s:Skill) ON (s.category);

// ---- Requirement filters (if used) ----
CREATE INDEX requirement_type IF NOT EXISTS
FOR (req:Requirement) ON (req.type);

CREATE INDEX requirement_priority IF NOT EXISTS
FOR (req:Requirement) ON (req.priority);

// ---- Optional nodes ----
CREATE INDEX cert_name_raw IF NOT EXISTS
FOR (c:Certification) ON (c.name_raw);

CREATE INDEX language_name_raw IF NOT EXISTS
FOR (l:Language) ON (l.name_raw);

// ----------------------------------------------------------------------------
// 3) OPTIONAL "DOCUMENT" LAYER (recommended for explainability)
//    If you want: store sources (CVs, RFP docs) and link extracted facts.
// ----------------------------------------------------------------------------

// This is optional. Uncomment if you want to track provenance.
// CREATE CONSTRAINT document_id_unique IF NOT EXISTS
// FOR (d:Document)
// REQUIRE d.doc_id IS UNIQUE;

// CREATE INDEX document_type IF NOT EXISTS
// FOR (d:Document) ON (d.doc_type);

// ----------------------------------------------------------------------------
// 4) NOTES: NODE & RELATIONSHIP PROPERTY CONVENTIONS
// ----------------------------------------------------------------------------
//
// This file defines constraints/indexes only. Neo4j doesn't require "DDL" for labels.
// But you should follow these conventions in your ingest/upsert:
//
// (Person)
//   person_id: string (UUID/email/hash)  [REQUIRED, UNIQUE]
//   name: string
//   seniority: string  (junior/mid/senior/staff/principal)
//   location: string   (e.g. "PL", "Warsaw", "Remote-EU")
//   timezone: string   (e.g. "Europe/Warsaw")
//   rate_min: float    (hourly)
//   rate_max: float
//   updated_at: datetime()
//
// (Skill)
//   name_norm: string  [REQUIRED, UNIQUE]  -> lower, trim, collapse spaces, map synonyms
//   name_raw: string
//   category: string   (e.g. "programming", "cloud", "data", "soft")
//
// (Project)
//   project_id: string [REQUIRED, UNIQUE]
//   name: string
//   client: string
//   domain: string     (fintech, ecommerce, telco, etc.)
//   start_date: date() (optional)
//   end_date: date()   (optional)
//
// (RFP)
//   rfp_id: string     [REQUIRED, UNIQUE]
//   title: string
//   client: string
//   start_date: date()
//   end_date: date()
//   created_at: datetime()
//   status: string     (open/closed/won/lost)
//
// (Requirement) optional
//   req_id: string     [REQUIRED, UNIQUE]
//   type: string       ("skill", "language", "cert", "role", "constraint")
//   priority: string   ("required", "nice_to_have")
//   min_years: float   (optional)
//   level: string      (optional)
//   count: integer     (optional)
//   note: string       (optional)
//
// (Certification) optional
//   name_norm: string  [REQUIRED, UNIQUE]
//   name_raw: string
//
// (Language) optional
//   name_norm: string  [REQUIRED, UNIQUE] (e.g. "english", "polish")
//   name_raw: string
//
// RELATIONSHIPS:
//
// (Person)-[:HAS_SKILL {level, years, last_used_year}]->(Skill)
// (Person)-[:WORKED_ON {role, start_date: date(), end_date: date(), description}]->(Project)
// (Person)-[:ASSIGNED_TO {allocation: float, start_date: date(), end_date: date()}]->(Project)
//
// (RFP)-[:HAS_REQUIREMENT]->(Requirement)                     [optional path]
// (Requirement)-[:REQUIRES_SKILL]->(Skill)                    [optional path]
// (RFP)-[:NEEDS_SKILL {priority, min_years, level, count}]->(Skill)  [direct path, MVP]
//
// (Person)-[:SPEAKS {level}]->(Language)                      [optional]
// (Person)-[:HAS_CERT]->(Certification)                       [optional]
//
// Provenance (optional):
// (Document)-[:MENTIONS]->(Person/Skill/Project/RFP/Requirement) with {page, chunk_id}
//
// ----------------------------------------------------------------------------
// 5) SANITY CHECK QUERIES (optional)
// ----------------------------------------------------------------------------
//
// SHOW CONSTRAINTS;
// SHOW INDEXES;
//
// ============================================================================

