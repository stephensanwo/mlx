import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
from rich.console import Console

console = Console()


class Session:
    """Represents a chat session with history management."""
    
    def __init__(
        self,
        session_type: str,  # "chat" or "streaming"
        model_id: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
        preset: Optional[str] = None,
        **kwargs
    ):
        self.session_type = session_type
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.start_time = datetime.now().isoformat()
        self.model_id = model_id
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.preset = preset
        self.end_time: Optional[str] = None
        
        self.metadata = kwargs
        
        self.messages: List[Dict[str, Any]] = []
        self.total_exchanges = 0
        
        self.history_dir = Path("history")
        self.history_dir.mkdir(exist_ok=True)
        self.file_path = self.history_dir / f"{session_type}_{self.session_id}.json"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert session to dictionary format."""
        return {
            "session_id": self.session_id,
            "session_type": self.session_type,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "model": self.model_id,
            "system_prompt": self.system_prompt,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "preset": self.preset,
            "total_exchanges": self.total_exchanges,
            "messages": self.messages,
            "last_updated": datetime.now().isoformat(),
            **self.metadata
        }
    
    def add_exchange(
        self,
        user_input: str,
        assistant_response: str,
        response_time: float,
        token_count: Optional[int] = None,
        tokens_per_second: Optional[float] = None
    ) -> None:
        """Add a new exchange to the session."""
        exchange = {
            "timestamp": datetime.now().isoformat(),
            "user": user_input,
            "assistant": assistant_response,
            "response_time": round(response_time, 2)
        }
        
        if token_count is not None:
            exchange["token_count"] = token_count
        if tokens_per_second is not None:
            exchange["tokens_per_second"] = round(tokens_per_second, 2)
        
        self.messages.append(exchange)
        self.total_exchanges = len(self.messages)
    
    def get_recent_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent conversation history for context."""
        return self.messages[-limit:] if self.messages else []
    
    def clear_history(self) -> None:
        """Clear all conversation history."""
        self.messages = []
        self.total_exchanges = 0
    
    def finalize(self) -> None:
        """Mark session as completed."""
        self.end_time = datetime.now().isoformat()


class SessionManager:
    """Manages chat sessions and persistence."""
    
    def __init__(self):
        self.current_session: Optional[Session] = None
    
    def create_session(
        self,
        session_type: str,
        model_id: str,
        **kwargs
    ) -> Session:
        """Create a new session."""
        self.current_session = Session(
            session_type=session_type,
            model_id=model_id,
            **kwargs
        )
        
        if session_type == "streaming":
            console.print(f"[dim]Session will be saved to: {self.current_session.file_path}[/dim]")
        
        return self.current_session
    
    def save_session(self, session: Optional[Session] = None) -> None:
        """Save session metadata to file (for final save)."""
        if session is None:
            session = self.current_session
        
        if session is None:
            console.print("[yellow]No active session to save[/yellow]")
            return
        
        try:
            session.finalize()
            session.file_path.write_text(
                json.dumps(session.to_dict(), indent=2, ensure_ascii=False)
            )
            console.print(f"[dim]Session saved to {session.file_path}[/dim]")
        except Exception as e:
            console.print(f"[yellow]Could not save session: {e}[/yellow]")
    
    def save_exchange(
        self,
        user_input: str,
        assistant_response: str,
        response_time: float,
        token_count: Optional[int] = None,
        tokens_per_second: Optional[float] = None,
        session: Optional[Session] = None
    ) -> None:
        """Save a single exchange immediately to file."""
        if session is None:
            session = self.current_session
        
        if session is None:
            console.print("[yellow]No active session for exchange[/yellow]")
            return
        
        session.add_exchange(
            user_input=user_input,
            assistant_response=assistant_response,
            response_time=response_time,
            token_count=token_count,
            tokens_per_second=tokens_per_second
        )
        
        if session.session_type == "chat":
            self.save_session(session)
        else:
            self._save_exchange_to_file(session)
    
    def _save_exchange_to_file(self, session: Session) -> None:
        """Save exchange to file immediately (for streaming)."""
        try:
            if session.file_path.exists():
                with open(session.file_path, 'r') as f:
                    data = json.load(f)
            else:
                data = session.to_dict()
                data["messages"] = []
            
            data["messages"] = session.messages
            data["total_exchanges"] = session.total_exchanges
            data["last_updated"] = datetime.now().isoformat()
            
            session.file_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False)
            )
            
        except Exception as e:
            console.print(f"[yellow]Could not save exchange: {e}[/yellow]")
    
    def load_existing_history(self, session: Optional[Session] = None) -> List[Dict[str, Any]]:
        """Load existing conversation history from file."""
        if session is None:
            session = self.current_session
        
        if session is None or not session.file_path.exists():
            return []
        
        try:
            with open(session.file_path, 'r') as f:
                data = json.load(f)
            messages = data.get("messages", [])
            
            session.messages = messages
            session.total_exchanges = len(messages)
            
            return messages
        except Exception:
            return []
    
    def clear_session_history(self, session: Optional[Session] = None) -> None:
        """Clear conversation history and update file."""
        if session is None:
            session = self.current_session
        
        if session is None:
            return
        
        session.clear_history()
        
        if session.session_type == "streaming":
            try:
                data = session.to_dict()
                data["messages"] = []
                data["total_exchanges"] = 0
                session.file_path.write_text(
                    json.dumps(data, indent=2, ensure_ascii=False)
                )
            except Exception as e:
                console.print(f"[yellow]Could not clear history file: {e}[/yellow]")
    
    def get_session_info(self, session: Optional[Session] = None) -> Dict[str, Any]:
        """Get current session information."""
        if session is None:
            session = self.current_session
        
        if session is None:
            return {}
        
        current_exchanges = session.total_exchanges
        if session.session_type == "streaming" and session.file_path.exists():
            try:
                with open(session.file_path, 'r') as f:
                    data = json.load(f)
                current_exchanges = len(data.get("messages", []))
            except:
                pass
        
        return {
            "session_id": session.session_id,
            "session_type": session.session_type,
            "model": session.model_id,
            "exchanges": current_exchanges,
            "temperature": session.temperature,
            "max_tokens": session.max_tokens,
            "file_path": session.file_path.name,
            **session.metadata
        }
    
    def save_chat_data(
        self,
        question: str,
        answer: str,
        response_time: float,
        file_path: Optional[Path] = None,
        session: Optional[Session] = None
    ) -> None:
        """Save chat data to custom file (for chat command --save option)."""
        if session is None:
            session = self.current_session
        
        if session is None or file_path is None:
            return
        
        try:
            chat_data = {
                "timestamp": datetime.now().isoformat(),
                "model": session.model_id,
                "system_prompt": session.system_prompt,
                "preset": session.preset,
                "question": question,
                "answer": answer,
                "response_time": response_time
            }
            file_path.write_text(json.dumps(chat_data, indent=2, ensure_ascii=False))
            console.print(f"[dim]Saved to {file_path}[/dim]")
        except Exception as e:
            console.print(f"[yellow]Could not save to custom file: {e}[/yellow]") 