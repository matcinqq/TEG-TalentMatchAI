from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError


@dataclass(frozen=True)
class Neo4jConfig:
    uri: str
    user: str
    password: str
    database: str = "neo4j"

    @staticmethod
    def from_env(prefix: str = "NEO4J_") -> "Neo4jConfig":
        uri = os.getenv(f"{prefix}URI", "bolt://localhost:7687")
        user = os.getenv(f"{prefix}USER", "neo4j")
        password = os.getenv(f"{prefix}PASSWORD", "password123")
        database = os.getenv(f"{prefix}DATABASE", "neo4j")
        return Neo4jConfig(uri=uri, user=user, password=password, database=database)


class Neo4jClient:
    def __init__(self, config: Neo4jConfig):
        self.config = config
        self._driver = GraphDatabase.driver(config.uri, auth=(config.user, config.password))

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()

    def execute(
        self,
        cypher: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        database: Optional[str] = None,
        readonly: bool = False,
    ) -> List[Dict[str, Any]]:
        params = params or {}
        db = database or self.config.database

        def _run_and_collect(tx):
            res = tx.run(cypher, **params)
            # Consume inside the transaction:
            return res.data()  # list[dict]

        try:
            with self._driver.session(database=db) as session:
                if readonly:
                    return session.execute_read(_run_and_collect)
                return session.execute_write(_run_and_collect)
        except Neo4jError as e:
            raise RuntimeError(f"Neo4jError executing cypher: {e.message}") from e

    def ping(self) -> bool:
        rows = self.execute("RETURN 1 AS ok", readonly=True)
        return bool(rows and rows[0].get("ok") == 1)

    def __enter__(self) -> "Neo4jClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

