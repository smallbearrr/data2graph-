from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv(override=False)
except Exception:
    pass


def _env_str(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_optional_bool(name: str) -> Optional[bool]:
    value = os.getenv(name)
    if value is None:
        return None
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except Exception:
        return default


def _env_first(names: list[str], default: Optional[str] = None) -> Optional[str]:
    for name in names:
        value = _env_str(name)
        if value:
            return value
    return default


@dataclass(frozen=True)
class ProviderRuntimeSettings:
    api_key: Optional[str] = None
    url: Optional[str] = None
    model: Optional[str] = None


@dataclass(frozen=True)
class ExecutorSettings:
    model: Optional[str] = None
    non_code_model: Optional[str] = None
    code_model: Optional[str] = None
    provider: Optional[str] = None
    api_url: Optional[str] = None
    api_key: Optional[str] = None
    max_retries: int = 2
    timeout: Optional[float] = None
    serial: bool = True
    use_context: bool = True
    include_plan_outline: bool = True
    dependency_throttle: bool = True
    max_tasks: Optional[int] = None
    dag_concurrency: int = 3
    report_chapter_concurrency: int = 3


@dataclass(frozen=True)
class DecomposerSettings:
    max_depth: int = 5
    min_children: int = 2
    max_children: int = 10
    total_node_budget: int = 100
    model: Optional[str] = None
    provider: Optional[str] = None
    api_url: Optional[str] = None
    api_key: Optional[str] = None
    auto_on_create: bool = True
    stop_on_empty: bool = True
    retry_limit: int = 1
    allow_existing_children: bool = False
    enable_web_search: bool = True


@dataclass(frozen=True)
class SearchSettings:
    default_provider: str = 'builtin'
    builtin_provider: str = 'qwen'
    qwen_api_key: Optional[str] = None
    qwen_api_url: str = 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions'
    qwen_model: str = 'qwen-turbo'
    glm_api_key: Optional[str] = None
    glm_api_url: str = 'https://open.bigmodel.cn/api/paas/v4/chat/completions'
    glm_model: str = 'glm-4-flash'
    builtin_request_timeout: float = 40.0
    perplexity_api_key: Optional[str] = None
    perplexity_api_url: str = 'https://api.perplexity.ai/chat/completions'
    perplexity_model: str = 'sonar-pro'
    perplexity_timeout: float = 30.0


@dataclass(frozen=True)
class GraphRAGSettings:
    triples_path: str
    cache_ttl: int = 900
    max_top_k: int = 20
    max_hops: int = 2


@dataclass
class AppSettings:
    log_level: str = 'INFO'
    log_format: str = 'json'
    log_file: Optional[str] = None
    database_url: str = 'sqlite:///./tasks.db'
    base_url: Optional[str] = None
    glm_api_key: Optional[str] = None
    glm_api_url: str = 'https://open.bigmodel.cn/api/paas/v4/chat/completions'
    glm_model: str = 'glm-4-flash'
    glm_request_timeout: int = 60
    llm_request_timeout: int = 180
    llm_mock: bool = False
    llm_retries: int = 2
    llm_backoff_base: float = 0.5
    perplexity_api_key: Optional[str] = None
    perplexity_api_url: str = 'https://api.perplexity.ai/chat/completions'
    perplexity_model: str = 'sonar-reasoning-pro'
    doubao_api_key: Optional[str] = None
    doubao_api_url: str = 'https://ark.cn-beijing.volces.com/api/v3'
    doubao_model: str = 'doubao-seed-1-6-251015'
    moonshot_api_key: Optional[str] = None
    moonshot_api_url: str = 'https://api.moonshot.cn/v1'
    moonshot_model: str = 'kimi-k2-turbo-preview'
    deepseek_api_key: Optional[str] = None
    deepseek_api_url: str = 'https://api.deepseek.com'
    deepseek_model: str = 'deepseek-chat'
    grok_api_key: Optional[str] = None
    grok_api_url: str = 'https://api.x.ai/v1'
    grok_model: str = 'grok-4'
    gemini_api_key: Optional[str] = None
    gemini_api_url: str = 'https://generativelanguage.googleapis.com/v1beta/openai/'
    gemini_model: str = 'gemini-2.5-flash'
    qwen_api_key: Optional[str] = None
    qwen_api_url: str = 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions'
    qwen_model: str = 'qwen-turbo'
    llm_provider: str = 'glm'
    glm_embeddings_api_url: Optional[str] = None
    glm_embedding_model: str = 'embedding-3'
    glm_embedding_dimension: int = 1536
    glm_batch_size: int = 25
    semantic_default_k: int = 5
    semantic_min_similarity: float = 0.3
    glm_max_retries: int = 3
    glm_retry_delay: float = 1.0
    glm_debug: bool = False
    embedding_cache_size: int = 10000
    embedding_cache_persistent: bool = True
    ctx_debug: bool = False
    budget_debug: bool = False
    decomp_debug: bool = False
    global_index_path: str = 'INDEX.md'
    openai_api_key: Optional[str] = None
    xai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    tavily_api_key: Optional[str] = None
    backend_host: str = '0.0.0.0'
    backend_port: int = 9000
    cors_origins: str = 'http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001'
    chat_include_action_summary: bool = True
    job_log_retention_days: int = 30
    job_log_max_rows: int = 10000
    sim_user_model: str = 'qwen3-max'
    sim_judge_model: str = 'qwen3-max'
    sim_default_turns: int = 5
    sim_max_turns: int = 10
    sim_default_goal: str = "Refine the currently bound plan to better achieve the user's objectives."
    memory_auto_save_enabled: bool = True
    memory_retrieve_enabled: bool = True
    memory_query_limit: int = 5
    memory_min_similarity: float = 0.6
    memory_text_similarity: float = 1.0


@dataclass(frozen=True)
class RuntimeConfig:
    app: AppSettings
    executor: ExecutorSettings
    decomposer: DecomposerSettings
    search: SearchSettings
    graph_rag: GraphRAGSettings
    llm_providers: Dict[str, ProviderRuntimeSettings] = field(default_factory=dict)
    crewai_verbose: bool = False
    crewai_report_runtime_enabled: bool = True
    crewai_report_tracing: Optional[bool] = None


def _build_app_settings() -> AppSettings:
    settings = AppSettings(
        log_level=_env_str('LOG_LEVEL', 'INFO') or 'INFO',
        log_format=_env_str('LOG_FORMAT', 'json') or 'json',
        log_file=_env_str('LOG_FILE'),
        database_url=_env_str('DATABASE_URL', 'sqlite:///./tasks.db') or 'sqlite:///./tasks.db',
        base_url=_env_str('BASE_URL'),
        glm_api_key=_env_str('GLM_API_KEY'),
        glm_api_url=_env_str('GLM_API_URL', 'https://open.bigmodel.cn/api/paas/v4/chat/completions') or 'https://open.bigmodel.cn/api/paas/v4/chat/completions',
        glm_model=_env_str('GLM_MODEL', 'glm-4-flash') or 'glm-4-flash',
        glm_request_timeout=_env_int('GLM_REQUEST_TIMEOUT', 60),
        llm_request_timeout=_env_int('LLM_REQUEST_TIMEOUT', 180),
        llm_mock=_env_bool('LLM_MOCK', False),
        llm_retries=_env_int('LLM_RETRIES', 2),
        llm_backoff_base=_env_float('LLM_BACKOFF_BASE', 0.5),
        perplexity_api_key=_env_str('PERPLEXITY_API_KEY'),
        perplexity_api_url=_env_str('PERPLEXITY_API_URL', 'https://api.perplexity.ai/chat/completions') or 'https://api.perplexity.ai/chat/completions',
        perplexity_model=_env_str('PERPLEXITY_MODEL', 'sonar-reasoning-pro') or 'sonar-reasoning-pro',
        doubao_api_key=_env_first(['DOUBAO_API_KEY', 'ARK_API_KEY']),
        doubao_api_url=_env_str('DOUBAO_API_URL', 'https://ark.cn-beijing.volces.com/api/v3') or 'https://ark.cn-beijing.volces.com/api/v3',
        doubao_model=_env_str('DOUBAO_MODEL', 'doubao-seed-1-6-251015') or 'doubao-seed-1-6-251015',
        moonshot_api_key=_env_str('MOONSHOT_API_KEY'),
        moonshot_api_url=_env_str('MOONSHOT_API_URL', 'https://api.moonshot.cn/v1') or 'https://api.moonshot.cn/v1',
        moonshot_model=_env_str('MOONSHOT_MODEL', 'kimi-k2-turbo-preview') or 'kimi-k2-turbo-preview',
        deepseek_api_key=_env_str('DEEPSEEK_API_KEY'),
        deepseek_api_url=_env_str('DEEPSEEK_API_URL', 'https://api.deepseek.com') or 'https://api.deepseek.com',
        deepseek_model=_env_str('DEEPSEEK_MODEL', 'deepseek-chat') or 'deepseek-chat',
        grok_api_key=_env_first(['GROK_API_KEY', 'XAI_API_KEY']),
        grok_api_url=_env_first(['GROK_API_URL', 'XAI_API_URL'], 'https://api.x.ai/v1') or 'https://api.x.ai/v1',
        grok_model=_env_first(['GROK_MODEL', 'XAI_MODEL'], 'grok-4') or 'grok-4',
        gemini_api_key=_env_str('GEMINI_API_KEY'),
        gemini_api_url=_env_str('GEMINI_API_URL', 'https://generativelanguage.googleapis.com/v1beta/openai/') or 'https://generativelanguage.googleapis.com/v1beta/openai/',
        gemini_model=_env_str('GEMINI_MODEL', 'gemini-2.5-flash') or 'gemini-2.5-flash',
        qwen_api_key=_env_str('QWEN_API_KEY'),
        qwen_api_url=_env_str('QWEN_API_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions') or 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',
        qwen_model=_env_str('QWEN_MODEL', 'qwen-turbo') or 'qwen-turbo',
        llm_provider=_env_str('LLM_PROVIDER', 'glm') or 'glm',
        glm_embeddings_api_url=_env_str('GLM_EMBEDDINGS_API_URL'),
        glm_embedding_model=_env_str('GLM_EMBEDDING_MODEL', 'embedding-3') or 'embedding-3',
        glm_embedding_dimension=_env_int('GLM_EMBEDDING_DIM', 1536),
        glm_batch_size=_env_int('GLM_BATCH_SIZE', 25),
        semantic_default_k=_env_int('SEMANTIC_DEFAULT_K', 5),
        semantic_min_similarity=_env_float('SEMANTIC_MIN_SIMILARITY', 0.3),
        glm_max_retries=_env_int('GLM_MAX_RETRIES', 3),
        glm_retry_delay=_env_float('GLM_RETRY_DELAY', 1.0),
        glm_debug=_env_bool('GLM_DEBUG', False),
        embedding_cache_size=_env_int('EMBEDDING_CACHE_SIZE', 10000),
        embedding_cache_persistent=_env_bool('EMBEDDING_CACHE_PERSISTENT', True),
        ctx_debug=_env_bool('CTX_DEBUG', False) or _env_bool('CONTEXT_DEBUG', False),
        budget_debug=_env_bool('BUDGET_DEBUG', False),
        decomp_debug=_env_bool('DECOMP_DEBUG', False),
        global_index_path=_env_str('GLOBAL_INDEX_PATH', 'INDEX.md') or 'INDEX.md',
        openai_api_key=_env_first(['OPENAI_API_KEY', 'GPT_API_KEY']),
        xai_api_key=_env_first(['XAI_API_KEY', 'GROK_API_KEY']),
        anthropic_api_key=_env_first(['ANTHROPIC_API_KEY', 'CLAUDE_API_KEY']),
        tavily_api_key=_env_str('TAVILY_API_KEY'),
        backend_host=_env_str('BACKEND_HOST', '0.0.0.0') or '0.0.0.0',
        backend_port=_env_int('BACKEND_PORT', 9000),
        cors_origins=_env_str('CORS_ORIGINS', 'http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001') or '',
        chat_include_action_summary=_env_bool('CHAT_INCLUDE_ACTION_SUMMARY', True),
        job_log_retention_days=_env_int('JOB_LOG_RETENTION_DAYS', 30),
        job_log_max_rows=_env_int('JOB_LOG_MAX_ROWS', 10000),
        sim_user_model=_env_str('SIM_USER_MODEL', 'qwen3-max') or 'qwen3-max',
        sim_judge_model=_env_str('SIM_JUDGE_MODEL', 'qwen3-max') or 'qwen3-max',
        sim_default_turns=_env_int('SIM_DEFAULT_TURNS', 5),
        sim_max_turns=_env_int('SIM_MAX_TURNS', 10),
        sim_default_goal=_env_str('SIM_DEFAULT_GOAL', "Refine the currently bound plan to better achieve the user's objectives.") or '',
        memory_auto_save_enabled=_env_bool('MEMORY_AUTO_SAVE_ENABLED', True),
        memory_retrieve_enabled=_env_bool('MEMORY_RETRIEVE_ENABLED', True),
        memory_query_limit=_env_int('MEMORY_QUERY_LIMIT', 5),
        memory_min_similarity=_env_float('MEMORY_MIN_SIMILARITY', 0.6),
        memory_text_similarity=_env_float('MEMORY_TEXT_SIMILARITY', 1.0),
    )
    if not settings.base_url:
        settings.base_url = f'http://{settings.backend_host}:{settings.backend_port}'
    return settings


def _build_executor_settings() -> ExecutorSettings:
    shared_model = _env_str('PLAN_EXECUTOR_MODEL')
    non_code_model = _env_str('PLAN_EXECUTOR_NON_CODE_MODEL', shared_model)
    code_model = _env_str('PLAN_EXECUTOR_CODE_MODEL', non_code_model)
    max_tasks_raw = _env_str('PLAN_EXECUTOR_MAX_TASKS')
    max_tasks = None
    if max_tasks_raw:
        try:
            parsed = int(max_tasks_raw)
            if parsed > 0:
                max_tasks = parsed
        except Exception:
            max_tasks = None
    return ExecutorSettings(
        model=shared_model,
        non_code_model=non_code_model,
        code_model=code_model,
        provider=_env_str('PLAN_EXECUTOR_PROVIDER'),
        api_url=_env_str('PLAN_EXECUTOR_API_URL'),
        api_key=_env_str('PLAN_EXECUTOR_API_KEY'),
        max_retries=max(1, _env_int('PLAN_EXECUTOR_MAX_RETRIES', 2)),
        timeout=float(_env_str('PLAN_EXECUTOR_TIMEOUT', '0') or 0) or None,
        serial=_env_bool('PLAN_EXECUTOR_SERIAL', True),
        use_context=_env_bool('PLAN_EXECUTOR_USE_CONTEXT', True),
        include_plan_outline=_env_bool('PLAN_EXECUTOR_INCLUDE_OUTLINE', True),
        dependency_throttle=_env_bool('PLAN_EXECUTOR_DEP_THROTTLE', True),
        max_tasks=max_tasks,
        dag_concurrency=max(1, _env_int('PLAN_EXECUTOR_DAG_CONCURRENCY', 3)),
        report_chapter_concurrency=max(1, _env_int('PLAN_EXECUTOR_REPORT_CHAPTER_CONCURRENCY', 3)),
    )


def _build_decomposer_settings() -> DecomposerSettings:
    min_children = max(1, _env_int('DECOMP_MIN_CHILDREN', 2))
    max_children = max(min_children, _env_int('DECOMP_MAX_CHILDREN', 10))
    return DecomposerSettings(
        max_depth=_env_int('DECOMP_MAX_DEPTH', 5),
        min_children=min_children,
        max_children=max_children,
        total_node_budget=_env_int('DECOMP_TOTAL_NODE_BUDGET', 100),
        model=_env_str('DECOMP_MODEL'),
        provider=_env_str('DECOMP_PROVIDER'),
        api_url=_env_str('DECOMP_API_URL'),
        api_key=_env_str('DECOMP_API_KEY'),
        auto_on_create=_env_bool('DECOMP_AUTO_ON_CREATE', True),
        stop_on_empty=_env_bool('DECOMP_STOP_ON_EMPTY', True),
        retry_limit=_env_int('DECOMP_RETRY_LIMIT', 1),
        allow_existing_children=_env_bool('DECOMP_ALLOW_EXISTING_CHILDREN', False),
        enable_web_search=_env_bool('DECOMP_ENABLE_WEB_SEARCH', True),
    )


def _build_search_settings(app: AppSettings) -> SearchSettings:
    return SearchSettings(
        default_provider=_env_str('DEFAULT_WEB_SEARCH_PROVIDER', 'builtin') or 'builtin',
        builtin_provider=_env_str('BUILTIN_SEARCH_PROVIDER', 'qwen') or 'qwen',
        qwen_api_key=app.qwen_api_key,
        qwen_api_url=app.qwen_api_url,
        qwen_model=app.qwen_model,
        glm_api_key=app.glm_api_key,
        glm_api_url=app.glm_api_url,
        glm_model=app.glm_model,
        builtin_request_timeout=_env_float('WEB_SEARCH_BUILTIN_TIMEOUT', 40.0),
        perplexity_api_key=app.perplexity_api_key,
        perplexity_api_url=app.perplexity_api_url,
        perplexity_model=_env_str('PERPLEXITY_MODEL', 'sonar-pro') or 'sonar-pro',
        perplexity_timeout=_env_float('WEB_SEARCH_PERPLEXITY_TIMEOUT', 30.0),
    )


def _build_graph_rag_settings() -> GraphRAGSettings:
    root_dir = _env_str('GRAPH_RAG_ROOT_DIR')
    default_path = os.path.abspath(os.path.join(
        root_dir or Path(__file__).resolve().parent,
        '..',
        '..',
        'services',
        'foundation',
        'tools_impl',
        'graph_rag',
        'Triples',
        'all_triples.csv',
    ))
    return GraphRAGSettings(
        triples_path=_env_str('GRAPH_RAG_TRIPLES_PATH', default_path) or default_path,
        cache_ttl=max(0, _env_int('GRAPH_RAG_CACHE_TTL', 900)),
        max_top_k=max(1, _env_int('GRAPH_RAG_MAX_TOP_K', 20)),
        max_hops=max(0, _env_int('GRAPH_RAG_MAX_HOPS', 2)),
    )


def _build_llm_providers(app: AppSettings) -> Dict[str, ProviderRuntimeSettings]:
    return {
        'glm': ProviderRuntimeSettings(app.glm_api_key, app.glm_api_url, app.glm_model),
        'perplexity': ProviderRuntimeSettings(app.perplexity_api_key, app.perplexity_api_url, app.perplexity_model),
        'qwen': ProviderRuntimeSettings(app.qwen_api_key, app.qwen_api_url, app.qwen_model),
        'doubao': ProviderRuntimeSettings(app.doubao_api_key, app.doubao_api_url, app.doubao_model),
        'moonshot': ProviderRuntimeSettings(app.moonshot_api_key, app.moonshot_api_url, app.moonshot_model),
        'deepseek': ProviderRuntimeSettings(app.deepseek_api_key, app.deepseek_api_url, app.deepseek_model),
        'grok': ProviderRuntimeSettings(app.grok_api_key, app.grok_api_url, app.grok_model),
        'gemini': ProviderRuntimeSettings(app.gemini_api_key, app.gemini_api_url, app.gemini_model),
    }

@lru_cache(maxsize=1)
def get_runtime_config() -> RuntimeConfig:
    app = _build_app_settings()
    return RuntimeConfig(
        app=app,
        executor=_build_executor_settings(),
        decomposer=_build_decomposer_settings(),
        search=_build_search_settings(app),
        graph_rag=_build_graph_rag_settings(),
        llm_providers=_build_llm_providers(app),
        crewai_verbose=_env_bool('CREWAI_VERBOSE', False),
        crewai_report_runtime_enabled=_env_bool('CREWAI_REPORT_RUNTIME_ENABLED', True),
        crewai_report_tracing=_env_optional_bool('CREWAI_REPORT_TRACING'),
    )


def get_settings() -> AppSettings:
    return get_runtime_config().app


def reset_runtime_config_cache() -> None:
    get_runtime_config.cache_clear()  # type: ignore[attr-defined]
