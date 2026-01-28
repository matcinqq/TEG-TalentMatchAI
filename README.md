# TalentMatch – Business Intelligence Chatbot
This project is a proof-of-concept of a chat-based system for answering business intelligence queries about people, skills, projects, and availability.

The main goal of the project is to build a working end-to-end system that:
- extracts structured knowledge from unstructured documents,
- stores it in a knowledge graph,
- answers complex business queries in a reliable way.
- provides ease of use higher than creating complex SQL queries

## Problem
Companies often need to answer questions such as "who has a given skill?" or "who is the best fit for a certain project?"

These questions require reasoning over relationships, aggregation and counting, temporal logic and what-if analysis.
Such queries are difficult to answer correctly using only document-based retrieval.

## Solution
The system consists of the following components:

### 1. Data ingestion
CVs and RFPs are provided as PDF files.
An LLM extracts structured information (skills, roles, requirements).
The extracted data is stored as JSON.

### 2. Knowledge graph
Data is stored in a Neo4j graph database.
Core entities include:
  - Person
  - Skill
  - Project
  - RFP
Relationships represent skills, assignments, and requirements.

### 3. Query engine
Users can ask questions in natural language.
Queries are classified into different types:
  filtering
  counting
  aggregation
  temporal (time related)
  reasoning / matching
  scenarios
Each query type is handled using deterministic graph queries (Cypher).

### 4. User interface
A Streamlit application provides a simple chat-like interface, where results are presented in a structured form (tables, metrics).
The interface itself is simple and intuitive.

## Graph-Based Reasoning
The core of the system is the knowledge graph.

Using a graph database allows the system to:
- explicitly represent relationships between people, skills, projects, and time,
- traverse relationships to answer queries,
- compute availability and allocations deterministically,
- support scenario simulations without modifying the underlying data.

In addition, using GraphRAG prevents errors from hallucinations.

## Evaluation
The project includes a small evaluation comparing a graph-based query approach to a baseline vector-based RAG approach.

## Usage:
The Neo4j component of the program requires a Docker container, for which a compose file is provided in the program files.
To run the program, execute the "start.sh" script. 
To run the evaluation of GraphRAG vs baseline, execute the "run_eval.sh" script.

The program requires a ".env" file setting up the connection with the LLM and Neo4j.