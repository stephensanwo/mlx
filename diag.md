### Unified Memory Architecture

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'fontSize': '12px', 'fontFamily': 'Arial' }, 'width': '800px', 'height': '500px'}}%%
graph TD
   subgraph "Apple Silicon Unified Memory" ["Apple Silicon Unified Memory"]
       subgraph "Memory Pool" ["Memory Pool"]
       C[CPU]
       C[GPU]       
       C --- D
   end
   end
   
   subgraph "Traditional Architecture" ["Traditional Architecture"]
       A[CPU]
       B[GPU]

       A -.->|Data Transfer<br/>Bottleneck| B
       B -.->|Data Transfer<br/>Bottleneck| A
   end

```

KV Cache 

```mermaid
sequenceDiagram
    participant U as User
    participant M as Model
    participant C as KV Cache
    
    Note over U,C: First Question
    U->>M: "Write a quicksort function"
    M->>C: Cache K,V for input tokens
    M->>U: "def quicksort(arr)..."
    M->>C: Cache K,V for all generated tokens
    
    Note over U,C: Second Question - Reuses Cache
    U->>M: "Add ability to sort in both ascending and descending"
    M->>C: Retrieve ALL cached K,V from previous conversation
    Note over C: Cache contains: input + quicksort function
    M->>C: Only compute K,V for new input tokens
    M->>U: "def quicksort(arr, ascending=True)..."
    M->>C: Cache K,V for newly generated tokens
```

```mermaid
sequenceDiagram
    participant U as User
    participant M as Model
    participant C as KV Cache
    
    U->>M: "Hello, how are"
    M->>C: Store K,V for "Hello, how are"
    M->>U: "you doing today?"
    
    U->>M: "you doing today? What's"
    M->>C: Retrieve stored K,V
    M->>C: Add K,V for new tokens
    M->>U: "the weather like?"
```


### Decision Tree

```mermaid
graph LR
   A[AI Task Needed] --> B{Is this task<br/>time-sensitive?}
   
   B -->|Yes| C{Do I need<br/>cutting-edge<br/>reasoning?}
   B -->|No| D{What type<br/>of task?}
   
   C -->|Yes| E[Use Cloud LLM<br/>Claude Opus/GPT-4]
   C -->|No| F[Try Local First<br/>Fall back to Cloud]
   
   D --> G{Code Completion<br/>Debugging<br/>Documentation}
   D --> H{Complex Analysis<br/>Research<br/>Creative Writing}
   D --> I{Data Processing<br/>Summarization<br/>Q&A}
   
   G --> J[Local LLM<br/>7B-13B models<br/>2-5 sec response]
   
   H --> K{Budget constraints<br/>this month?}
   K -->|Yes| L[Local 70B model<br/>if you have 64GB RAM]
   K -->|No| E
   
   I --> M{Privacy sensitive<br/>data involved?}
   M -->|Yes| N[Local LLM<br/>Keep data on device]
   M -->|No| O{Rate limits<br/>reached today?}
   
   O -->|Yes| N
   O -->|No| P[Cloud LLM<br/>Better accuracy]
   
   style E fill:#ffcccc
   style J fill:#ccffcc
   style N fill:#ccffcc
   style L fill:#ffffcc
   style P fill:#ffcccc
   ```


### Quantization

```mermaid
graph LR
    A[32-bit Weights<br/>4 bytes/weight] -->|Quantization| B[8-bit Weights<br/>1 byte/weight]
    B -->|Further Quantization| C[4-bit Weights<br/>0.5 bytes/weight]
    
    D[Model: 7B parameters<br/>FP32: 28GB] --> E[4-bit: 3.5GB<br/>8x smaller!]
```


### LORA

```mermaid
graph TB
   A[Base Model<br/>7B Parameters] --> B[Freeze Base Weights]
   C[Training Dataset<br/>JSONL Format] --> D[LoRA Training Process]
   
   B --> D
   D --> E[Create LoRA Adapters<br/>A: N×r, B: r×M]
   
   E --> F[Train Only Adapters<br/>~1% of parameters]
   F --> G[Save Adapters<br/>adapters.npz]
   
   H[Base Model + Adapters] --> I[Fine-tuned Model<br/>Ready for Inference]
   B --> H
   G --> H
   
   J[Lightweight<br/>Few MB] --> G
   K[Task-Specific<br/>Knowledge] --> F
```

### QLoRA


```mermaid
graph TB
   A[Base Model<br/>7B Parameters] --> B[Quantize to 4-bit<br/>28GB → 3.5GB]
   C[Training Dataset<br/>JSONL Format] --> D[QLoRA Training Process]
   
   B --> E[Freeze Quantized Weights]
   E --> D
   D --> F[Create LoRA Adapters<br/>A: N×r, B: r×M<br/>Full Precision]
   
   F --> G[Train Only Adapters<br/>Base model stays frozen]
   G --> H[Save Adapters<br/>adapters.npz]
   
   I[Quantized Base + Adapters] --> J[Fine-tuned Model<br/>Low Memory Usage]
   E --> I
   H --> I
   
   K[4-bit Base: 3.5GB<br/>Adapters: 50MB<br/>Total: ~4GB] --> I
```