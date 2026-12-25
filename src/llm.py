import os
import sys
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from src.logger import logger
from src.exception import CustomException

load_dotenv()


def get_llm(use_fallback: bool = False):
    """
    Returns a native BaseChatModel instance compatible with create_deep_agent().
    Uses max_retries for transient 503/429 errors and supports switching to a fallback model.
    """
    try:
        google_api_key = os.getenv("GOOGLE_API_KEY")
        groq_api_key = os.getenv("GROQ_API_KEY")

        if use_fallback and groq_api_key:
            logger.info("Using fallback LLM: Groq Llama 3.3 70B")
            return ChatGroq(
                model="llama-3.3-70b-versatile",
                api_key=groq_api_key,
                temperature=0.3,
                max_retries=3,
            )

        if not google_api_key:
            raise ValueError("GOOGLE_API_KEY is missing in your .env file.")

        logger.info("Using primary LLM: Gemini 3.5 Flash-Lite")
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=google_api_key,
            temperature=0.3,
            max_retries=3,
        )

    except Exception as e:
        raise CustomException(e, sys)