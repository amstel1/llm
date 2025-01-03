from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from llama_cpp import Llama, LlamaGrammar
from typing import List, Optional, Dict
from pydantic_settings import BaseSettings, SettingsConfigDict
from loguru import logger

# --- Configuration ---
class Settings(BaseSettings):
    model_path: str
    n_gpu_layers: Optional[int] = None  # Example optional parameter
    chat_format: Optional[str] = None
    verbose: bool = False
    stream: bool = True
    model_config = SettingsConfigDict(env_file=".env")


config = Settings()

# --- Global variable to hold the loaded model ---
llm: Optional[Llama] = None

app = FastAPI()

# --- Request and Response Models ---
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    messages: List[ChatMessage]
    assistant_prefix: Optional[str] = None
    temperature: float = 0.0
    top_p: Optional[float] = 0.95
    stream: Optional[bool] = False
    stop: Optional[List[str]] = Field(default_factory=lambda: ['<|im_end|>'])
    max_tokens: Optional[int] = -1
    repeat_penalty: float = 1.1
    top_k: Optional[int] = 40
    grammar: Optional[str] = None

class ChatCompletionResponse(BaseModel):
    choices: List[dict]
    # Add other fields from the create_chat_completion response if needed

# --- Helper Function to Get Chat Format ---
# def get_chat_format(llm_instance: Llama) -> Optional[str]:
#     """Attempts to determine the chat format of the model."""
#     if llm_instance.chat_format:
#         logger.info('good')
#         print(llm_instance.chat_format)
#         return llm_instance.chat_format
#     if llm_instance.tokenizer.chat_template:
#         logger.info('bad')
#         return "hf"  # Assuming 'hf' for models with chat_template
#     logger.info('bad')
#     return "llama-2"  # Default fallback

# --- Endpoints ---
# --- Startup Event Handler ---
@app.on_event("startup")
async def load_llm():
    """Loads the language model into memory on startup."""
    global llm
    try:
        llm = Llama(
            model_path=config.model_path,
            n_gpu_layers=config.n_gpu_layers,
            chat_format=config.chat_format,
            verbose=config.verbose,
            n_batch=512,
            n_ctx=8192,
            f16_kv=True,
            flash_attn=True,
        )
        print(f"Model loaded successfully from {config.model_path}")
    except FileNotFoundError:
        print(f"Error: Model file not found at {config.model_path}")
        # Consider raising an exception here to prevent the app from starting if the model is critical
    except Exception as e:
        print(f"Error loading model: {e}")
        # Consider raising an exception here to prevent the app from starting if the model is critical

@app.post("/chat_completion", response_model=ChatCompletionResponse)
async def chat_completion(request: ChatCompletionRequest):
    """Generates a chat completion response."""
    global llm
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please check the server logs for startup errors.")

    messages = [m.dict() for m in request.messages]

    if request.grammar:
        grammar = LlamaGrammar.from_file(file=request.grammar)
    else:
        grammar = None

    chat_format = 'qwen'
    if request.assistant_prefix:
        prompt = format_qwen_prompt(request.messages, request.assistant_prefix)
        logger.warning(prompt)
    else:
        prompt = format_qwen_prompt(request.messages)
    try:
        response = llm.create_completion(
            prompt=prompt,
            temperature=request.temperature,
            top_p=request.top_p,
            stream=request.stream,
            stop=[
                     "<|im_end|>"  # Important: Add the end-of-message tag
                 ]
                 + ([] if not request.stop else request.stop),
            max_tokens=request.max_tokens,
            repeat_penalty=request.repeat_penalty,
            top_k=request.top_k,
            grammar=grammar,
        )
        # response = llm.create_completion(  # Use create_completion for raw prompt
        #     prompt=prompt,
        #     temperature=request.temperature,
        #     top_p=request.top_p,
        #     stream=request.stream,
        #     stop=[chat_formatter.get_stop()] + ([] if not request.stop else request.stop),
        #     max_tokens=request.max_tokens,
        #     repeat_penalty=request.repeat_penalty,
        #     top_k=request.top_k,
        #     chat_format=None  # Disable automatic chat formatting
        # )
        logger.critical(response)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during chat completion: {e}")


def format_qwen_prompt(messages: List[Dict[str, str]], assistant_prefix: str = None) -> str:
    """
    Formats a list of messages into a prompt string suitable for Qwen models
    using the ChatML format.

    Args:
        messages: A list of dictionaries, where each dictionary represents a message
                  and has the keys "role" (str) and "content" (str).
                  The "role" should be one of "system", "user", or "assistant".

    Returns:
        A string representing the formatted prompt.
    """
    prompt = ""
    for i, message in enumerate(messages):
        if i == 0 and message.role == "system":
            prompt += f"<|im_start|>system\n{message.content}<|im_end|>\n"
        elif i == 0 and message.role != "system":
            prompt = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"  # Default system message

        if message.role == "user":
            prompt += f"<|im_start|>user\n{message.content}<|im_end|>\n"
        elif message.role == "assistant":
            prompt += f"<|im_start|>assistant\n{message.content}<|im_end|>\n"
        elif message.role == "system":
            pass
        else:
            raise ValueError(f"Invalid role: {message.role}")

    # Add the start tag for the assistant's turn
    prompt += "<|im_start|>assistant\n"
    if assistant_prefix:
        prompt += assistant_prefix

    logger.info(prompt)
    return prompt

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8002)