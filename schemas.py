from pydantic import BaseModel, Field, field_validator
from typing import Optional, Annotated, List, Dict, Any, TypedDict
from langchain.schema import BaseMessage
from datetime import datetime
import re
from utils import get_iata_code

class FlightSearchInput(BaseModel):
    origin: Annotated[
        str, 
        Field(description="The departure city airport code (e.g., if user inputs 'Kolkata', convert it to 'CCU'). "
                         "If a city name is provided, automatically find the correct airport code and use that." )
    ]
    destination: Annotated[
        str, 
        Field(description="The departure city airport code (e.g., if user inputs 'Kolkata', convert it to 'CCU'). "
                         "If a city name is provided, automatically find the correct airport code and use that." )
    ]
    depart_date: Annotated[
        str, 
        Field(description="The departure date in YYYY-MM-DD format (e.g., '2024-08-15', 'tomorrow', '25th September').")
    ]
    return_date: Annotated[
        Optional[str], 
        Field(description="The return date in YYYY-MM-DD format (e.g., '2024-08-22', 'in one week'). "
                         "Optional for one-way trips.")
    ] = None
    passengers: Annotated[
        int, 
        Field(description="Number of passengers (defaults to 1).", ge=1, le=10)
    ] = 1

    @field_validator('origin', 'destination')
    @classmethod
    def convert_to_iata(cls, v):
        """Convert city names to IATA codes"""
        if not v:
            return v
        # If it's already a 3-letter uppercase code, return as-is
        if re.match(r'^[A-Z]{3}$', v.upper()):
            return v.upper()
        # Otherwise, convert using our function
        return get_iata_code(v)

class ToolCall(BaseModel):
    step_id: str
    tool_name: str
    input: dict
    result: Optional[dict] = None
    status: str = "pending"
    error: Optional[str] = None

class Itinerary(BaseModel):
    origin: Optional[str] = None
    destination: Optional[str] = None
    depart_date: Optional[str] = None
    return_date: Optional[str] = None
    passengers: int = 1


class AgentState(TypedDict):
    messages: List[BaseMessage]
    flight_options: List[Dict[str, Any]]
    current_hold: Dict[str, Any]
    passenger_info: Dict[str, Any]