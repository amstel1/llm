import httpx
import json
from loguru import logger
from typing import List, Dict

def route(message_list: List[Dict[str, str]], grammar: str,) -> str:
    return complete_chat_sql(message_list=message_list, grammar=grammar)

def complete_chat_sql(
        message_list: List[Dict[str, str]],
        assistant_prefix: str = None,
        **kwargs) -> str:  # Return type is now str
    url = "http://localhost:8002/chat_completion"
    headers = {"Content-Type": "application/json"}
    data = {
        "messages": message_list,
        "assistant_prefix": assistant_prefix,
        **kwargs,
    }

    full_response = ""  # Initialize an empty string to accumulate the response

    with httpx.Client() as client:
        with client.stream("POST", url, headers=headers, json=data) as response:
            if response.status_code == 200:
                for chunk in response.iter_text():
                    full_response += chunk  # Append each chunk to the string
            else:
                error_text = response.read()
                logger.error(f"Error: {response.status_code}")
                logger.error(error_text.decode())
                full_response = f"Error: {response.status_code}"  # Or handle error differently

    return full_response  # Return the complete string