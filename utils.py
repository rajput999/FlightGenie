from datetime import datetime, timedelta
from dateutil import parser
import re
from serpapi import GoogleSearch
from config import SERPAPI_KEY
import streamlit as st
from typing import Dict, Any, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain.chains import LLMChain
from config import SERPAPI_KEY, GOOGLE_API_KEY, OPENAI_API_KEY
from langchain_openai import ChatOpenAI


def parse_date(date_str, is_return_date=False):
    """
    Parse various date formats and convert to YYYY-MM-DD
    Handles relative dates like "tomorrow", "next week", etc.
    """
    if not date_str:
        return None
        
    # Convert to string if it's a datetime object
    if isinstance(date_str, datetime):
        return date_str.strftime("%Y-%m-%d")
    
    # Handle relative dates
    date_str = date_str.lower().strip()
    today = datetime.now().date()
    
    # Map common relative terms
    relative_map = {
        "today": today,
        "tomorrow": today + timedelta(days=1),
        "day after tomorrow": today + timedelta(days=2),
        "next week": today + timedelta(weeks=1),
        "in 2 weeks": today + timedelta(weeks=2),
        "next month": today + timedelta(days=30),  # Approximation
    }
    
    # Check if it's a relative date
    if date_str in relative_map:
        return relative_map[date_str].strftime("%Y-%m-%d")
    
    # Handle "X days from now" pattern
    days_match = re.search(r"(\d+)\s+days?\s+(?:from now|later)", date_str)
    if days_match:
        days = int(days_match.group(1))
        return (today + timedelta(days=days)).strftime("%Y-%m-%d")
    
    # Handle month names (e.g., "25th september")
    try:
        # Try to parse with dateutil
        parsed_date = parser.parse(date_str, dayfirst=True)
        return parsed_date.strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        # If all else fails, return as-is and let the API handle validation
        return date_str

def get_iata_code(city_name):
    """
    Use SerpAPI to search for IATA code of a city
    """
    try:
        # Search for the IATA code using SerpAPI
        params = {
            "engine": "google",
            "q": f"{city_name} airport IATA code",
            "api_key": SERPAPI_KEY
        }
        
        search = GoogleSearch(params)
        results = search.get_dict()
        
        # Try to extract IATA code from knowledge graph
        if "knowledge_graph" in results:
            kg = results["knowledge_graph"]
            if "iata" in kg:
                return kg["iata"].upper()
        
        # Try to extract from organic results
        if "organic_results" in results:
            for result in results["organic_results"]:
                snippet = result.get("snippet", "")
                # Look for 3-letter uppercase codes in the snippet
                import re
                iata_match = re.search(r'\b[A-Z]{3}\b', snippet)
                if iata_match:
                    return iata_match.group().upper()
        
        # If no IATA code found, return the original input
        return city_name.upper()
    
    except Exception as e:
        st.sidebar.error(f"Error getting IATA code for {city_name}: {str(e)}")
        return city_name.upper()
    
# Add this function to your utils.py
def extract_travel_info(user_message: str) -> Dict[str, Any]:
    """
    Extract travel information from natural language using LLM
    """
    extraction_prompt = """
    Extract flight search parameters from this user message. 
    Return ONLY JSON with: origin, destination, depart_date, return_date, passengers.
    Use null for missing values. Dates should be in natural language format.
    
    User message: {user_message}
    """
    
    try:
        # Use a simple LLM call to extract parameters
        extraction_llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=GOOGLE_API_KEY,
            temperature=0
        )
        # extraction_llm = ChatOpenAI(
        #     model_name="gpt-3.5-turbo",
        #     openai_api_key=OPENAI_API_KEY,
        #     temperature=0
        # )
        prompt = ChatPromptTemplate.from_template(extraction_prompt)
        chain = prompt | extraction_llm | JsonOutputParser()
        
        result = chain.invoke({"user_message": user_message})
        return result
    except:
        # Fallback to simple keyword matching if LLM extraction fails
        return extract_travel_info_fallback(user_message)

def extract_travel_info_fallback(user_message: str) -> Dict[str, Any]:
    """
    Fallback method using regex patterns to extract travel info
    """
    # Simple pattern matching as fallback
    patterns = {
        "origin": r"(?:from|departing from|leave from)\s+([A-Za-z\s]+)(?:\s|,|$)",
        "destination": r"(?:to|going to|destination)\s+([A-Za-z\s]+)(?:\s|,|$)",
        "depart_date": r"(?:on|departing|leaving)\s+([A-Za-z0-9\s]+)(?:\s|,|$)",
        "return_date": r"(?:return|come back|returning)\s+([A-Za-z0-9\s]+)(?:\s|,|$)",
        "passengers": r"(\d+)\s+(?:person|people|passenger|adult)"
    }
    
    result = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, user_message.lower())
        if match:
            result[key] = match.group(1).strip()
    
    return result