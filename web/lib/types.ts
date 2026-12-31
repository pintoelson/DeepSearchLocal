export type ProviderId = "ollama" | "openrouter" | "openai" | "anthropic" | "custom";

export type ThinkingLevel = "off" | "low" | "medium" | "high";

export interface ProviderPreset {
  id: ProviderId;
  label: string;
  requires_api_key: boolean;
  default_base_url: string;
  has_env_key: boolean;
  suggested_models: string[];
}

export interface ModelsResponse {
  default_provider: ProviderId;
  default_model: string;
  default_thinking_level?: ThinkingLevel;
  ollama_status: "online" | "offline";
  ollama_base_url: string;
  ollama_models: string[];
  ollama_thinking_support?: Record<string, boolean>;
  providers: ProviderPreset[];
}

export interface ProviderConfig {
  provider: ProviderId;
  model: string;
  baseUrl?: string;
  apiKey?: string;
  rememberKeyLocally?: boolean;
  thinkingLevel?: ThinkingLevel;
}

export type ServiceName = "ollama" | "qdrant" | "phoenix";

export interface DependencyHealth {
  status: "online" | "offline" | "degraded" | "disabled" | "starting" | "error";
  url: string;
  provider?: string;
  detail?: string;
}

export interface HealthResponse {
  status: string;
  service: string;
  dependencies: {
    ollama: DependencyHealth;
    qdrant: DependencyHealth;
    telemetry: DependencyHealth;
  };
}

export interface CitationMetadata {
  number: string;
  title: string;
  url: string;
  chunk_id: string;
  snippet: string;
}

export interface ChunkPreviewItem {
  chunk_id: string;
  title: string;
  url: string;
  snippet: string;
}

export type CitationMap = Record<string, CitationMetadata>;

export interface AgentStatusEvent {
  node: string;
  phase?: "started" | "completed";
  status: string;
  section?: string | null;
  section_index?: number | null;
  total_sections?: number | null;
  is_revision?: boolean | null;
  iteration: number;
  max_iterations: number;
  search_queries: string[];
  scraped_urls: string[];
  outline: string[];
  sections_completed: number;
  trace_id?: string;
  trace_url?: string;
}

export interface TokenEvent {
  token: string;
  node?: string;
  section?: string | null;
  iteration?: number;
  is_revision?: boolean;
  replace?: boolean;
}

export interface DoneEvent {
  session_id: string;
  topic: string;
  final_report: string;
  iterations: number;
  wall_clock_seconds: number;
  provider?: string;
  model?: string;
  trace_id?: string;
  trace_url?: string;
}

export interface ErrorEvent {
  error: string;
  node?: string;
}

export interface SessionSummary {
  session_id: string;
  topic: string;
  created_at: string;
  wall_clock_seconds: number;
  iterations: number;
  provider: string;
  model: string;
  citation_count: number;
  source_count: number;
}

export interface SessionRecord {
  session_id: string;
  topic: string;
  created_at: string;
  wall_clock_seconds: number;
  iterations: number;
  max_iterations: number;
  provider: string;
  model: string;
  outline: string[];
  search_queries: string[];
  scraped_urls: string[];
  citation_map: CitationMap;
  final_report: string;
  trace_id?: string | null;
  trace_url?: string | null;
}

export type PipelineNodeId =
  | "planner"
  | "search_scrape"
  | "ingestion"
  | "synthesis"
  | "reflection"
  | "compiler";

export interface NodeStepState {
  id: PipelineNodeId;
  label: string;
  status: "pending" | "active" | "completed" | "error";
  detail?: string;
}
