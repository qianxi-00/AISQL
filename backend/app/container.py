"""Application service container wiring settings, semantic catalog, guard, DB, LLM, ValueLinker, sessions, and V2 agent."""

from __future__ import annotations

from app.agent.graph import QueryAgent
from app.agent.intent import IntentPlanner
from app.agent.synthesizer import ReportSynthesizer
from app.config import Settings
from app.db.engine import DatabaseClient
from app.db.guard import SqlGuard
from app.llm.client import LLMRouterClient
from app.semantic.loader import SemanticCatalog
from app.semantic.retriever import SemanticRetriever
from app.semantic.themes import ThemeExecutor
from app.semantic.value_linker import ValueLinker
from app.storage.sessions import SessionStore


class AppContainer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.catalog = SemanticCatalog(
            semantic_dir=settings.resolved_semantic_dir,
            datasource=settings.datasource_name,
        )
        self.guard = SqlGuard(
            whitelist_tables=self.catalog.whitelist_tables,
            max_limit=settings.sql_max_limit,
            dialect=settings.db_dialect,
            allowed_schemas={settings.datasource_name, settings.db_name} if settings.db_name else {settings.datasource_name},
        )
        self.db = DatabaseClient(settings=settings)
        self.llm = LLMRouterClient(settings=settings)
        self.retriever = SemanticRetriever(catalog=self.catalog, settings=settings)
        self.value_linker = ValueLinker(catalog=self.catalog, db=self.db, guard=self.guard)
        self.sessions = SessionStore(db_path=settings.resolved_session_db_path)
        self.themes = ThemeExecutor(catalog=self.catalog, db=self.db, guard=self.guard)
        self.intent_planner = IntentPlanner(llm=self.llm, catalog=self.catalog, themes=self.themes)
        self.synthesizer = ReportSynthesizer(llm=self.llm)
        self.agent = QueryAgent(
            settings=settings,
            catalog=self.catalog,
            retriever=self.retriever,
            guard=self.guard,
            db=self.db,
            themes=self.themes,
            llm=self.llm,
            value_linker=self.value_linker,
            intent_planner=self.intent_planner,
            synthesizer=self.synthesizer,
        )

    def close(self) -> None:
        self.db.dispose()
