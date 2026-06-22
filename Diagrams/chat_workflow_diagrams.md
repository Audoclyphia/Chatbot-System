# Chatbot System Diagrams

## 1. Minimal Class Diagram
This diagram focuses on the core services involved in the chatbot system (`ChatService` and its dependencies), including their methods but omitting attributes and data models (like `ChatRequest` or `ChunkStream`) to keep it clean and minimal.

```mermaid
classDiagram
    %% API Layer
    class ChatRouter {
        +chat_stream(request)
        +get_history(session_id)
        +delete_session(session_id)
    }

    %% Data Models
    class ChatRequest {
        +query: str
        +user_id: str
        +project_id: str
        +session_id: str
        +repo_id: str
        +think: bool
    }
    class ChunkStream {
        +type: str
        +content: str
        +session_id: str
    }

    %% Core Services
    class ChatService {
        +chat(request, mcp, session, db)
    }

    class SessionService {
        +create_session()
        +get_session()
        +get_history()
        +add_turn()
        +persist_session()
    }

    %% Caching Layer
    class RedisCaching {
        +create_session()
        +get_session()
        +add_turn()
        +delete_session()
    }

    %% MCP Architecture
    class MCPClient {
        +call_tool(tool_name, parameters)
        +get_prompt(prompt_name, arguments)
    }
    class MCPServer {
        +execute_tool()
        +render_prompt()
    }
    class MCPTools {
        <<Interface>>
        +query_reformulator()
        +scope_check()
        +vector_search()
        +get_related_nodes()
        +rerank_nodes()
        +format_kg_context()
    }
    class MCPPrompts {
        <<Interface>>
        +system_prompt()
        +guardrail_prompt()
    }

    %% LLM & DB
    class LLMBase {
        +stream(prompt)
        +call_json(prompt)
    }

    class PostgreSQLDB {
        +get_session()
        +save_session()
        +get_history_messages()
        +save_message()
    }

    %% Relationships
    ChatRouter --> ChatRequest : receives
    ChatRouter --> ChunkStream : returns
    ChatRouter --> ChatService : calls
    
    ChatService --> ChatRequest : processes
    ChatService --> ChunkStream : yields
    ChatService --> SessionService : uses
    ChatService --> MCPClient : uses
    ChatService --> LLMBase : uses
    ChatService --> PostgreSQLDB : uses

    SessionService --> RedisCaching : uses
    
    MCPClient --> MCPServer : connects to
    MCPServer --> MCPTools : provides
    MCPServer --> MCPPrompts : provides
```

## 2. Sequence Diagram (Chat Workflow)
This diagram illustrates the full end-to-end chat pipeline executed in `ChatService.chat()`, including the parallel execution of the guardrail/query-reformulator and the alternate path for the `thinking` mode.

```mermaid
sequenceDiagram
    participant API as Client / API
    participant CS as ChatService
    participant SS as SessionService
    participant MCP as MCPClient
    participant LLM as LLMBase
    participant DB as PostgreSQLDB

    API->>CS: chat(request)
    
    %% Session History Retrieval
    CS->>SS: get_session(request.session_id)
    CS->>SS: get_history(...)
    opt Session Missing in Cache
        CS->>SS: rehydrate_session(...)
        SS->>DB: get_history_messages(...)
    end

    %% Fetch repo context if first turn
    opt First Turn & repo_id provided
        CS->>MCP: call_tool("get_cluster_summaries")
    end

    %% Guardrail and Query Reformulation
    par Parallel execution
        CS->>MCP: call_tool("query_reformulator")
        CS->>MCP: call_tool("scope_check")
    end

    alt scope_check == REJECTED
        CS-->>API: yield ChunkStream(error)
    else scope_check == PASSED
        %% Semantic Search
        CS->>MCP: call_tool("vector_search")
        
        %% Alternate Path: Thinking Mode
        alt request.think == True
            CS->>MCP: call_tool("get_related_nodes")
            Note right of CS: Graph Expansion
            CS->>MCP: call_tool("rerank_nodes")
            Note right of CS: Conditional Reranking
        end

        %% Context Assembly & Prompt Build
        CS->>MCP: call_tool("format_kg_context")
        CS->>MCP: get_prompt("system_prompt")
        
        %% LLM Streaming
        CS->>LLM: stream(prompt)
        loop LLM Response Stream
            LLM-->>CS: yield chunk
            CS-->>API: yield ChunkStream(token)
        end
        CS-->>API: yield ChunkStream(done)

        %% Save to Session
        CS->>SS: add_turn(query, full_response)
        opt First Turn
            CS->>LLM: call_json(prompt for title)
            CS->>SS: set_session_title(title)
        end
        CS->>SS: persist_session(db)
        SS->>DB: save_session(...) & save_message(...)
    end
```
