from langchain.tools import tool
from serpapi import GoogleSearch
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
import streamlit as st

from schemas import FlightSearchInput
from utils import parse_date
from config import SERPAPI_KEY

@tool(args_schema=FlightSearchInput)
def search_flights(origin: str, destination: str, depart_date: str, 
                  return_date: Optional[str] = None, passengers: int = 1) -> Dict[str, Any]:
    """Search flights using SerpAPI and return options."""
    # Note: The parameters are already validated and converted by the args_schema
    # Parse dates
    parsed_depart = parse_date(depart_date)
    parsed_return = parse_date(return_date) if return_date else None
    
    # Validate dates
    today = datetime.now().date()
    depart_date_obj = datetime.strptime(parsed_depart, "%Y-%m-%d").date()
    
    if depart_date_obj < today:
        return {"status": "error", "message": "Departure date cannot be in the past"}
    
    if parsed_return:
        return_date_obj = datetime.strptime(parsed_return, "%Y-%m-%d").date()
        if return_date_obj < depart_date_obj:
            return {"status": "error", "message": "Return date must be after departure date"}

    params = {
        "engine": "google_flights",
        "type": "2",
        "departure_id": origin,  # Already converted to IATA code by the schema
        "arrival_id": destination,  # Already converted to IATA code by the schema
        "outbound_date": parsed_depart,
        "return_date": parsed_return,
        "adults": passengers,
        "currency": "INR",
        "hl": "en",
        "api_key": SERPAPI_KEY
    }
    
    # Store API parameters in session state
    st.session_state.last_api_params = params
    st.session_state.origin_iata = origin
    st.session_state.destination_iata = destination
    
    try:
        search = GoogleSearch(params)
        results = search.get_dict()
        
        # Store API response in session state
        st.session_state.last_api_response = results

        return {
            "options": results.get("best_flights", [])[:5] if results.get("best_flights", []) else results.get("other_flights", [])[:5],
            "currency": "INR",
            "status": "success"
        }
    except Exception as e:
        # Store error in session state
        st.session_state.last_api_response = {"error": str(e)}
        return {"status": "error", "message": str(e)}


def hold_flight(option_id: str, passengers: int = 1) -> Dict[str, Any]:
    # Your hold flight implementation
    pass


def book_flight(hold_ref: str, passenger_info: Dict[str, Any]) -> Dict[str, Any]:
    # Your book flight implementation
    pass

TOOLS = [search_flights]