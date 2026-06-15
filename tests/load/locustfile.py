import os
import time
from jose import jwt
from dotenv import load_dotenv
from locust import HttpUser, between, task

load_dotenv()

# We need a JWT secret to mock authentication
JWT_SECRET = os.getenv("JWT_ACCESS_SECRET") or os.getenv("JWT_SECRET") or "test_secret"
JWT_ISSUER = os.getenv("JWT_ISSUER", "platform-backend")
JWT_AUDIENCE = os.getenv("JWT_AUDIENCE", "platform-backend-client")

def create_mock_jwt(user_id: str) -> str:
    payload = {
        "sub": user_id,
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "exp": int(time.time()) + 3600  # valid for 1 hour
    }
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")

class ChatbotUser(HttpUser):
    abstract = True
    wait_time = between(1, 3)

    def on_start(self):
        """Called when a Locust user starts before any task is scheduled."""
        # Use real IDs from environment, or fallback to dummy ones (which will fail DB validation if not mocked)
        self.user_id = os.getenv("TEST_USER_ID", f"test_user_{int(time.time() * 1000)}")
        self.project_id = os.getenv("TEST_PROJECT_ID", "test_project")
        self.repo_id = os.getenv("TEST_REPO_ID", "test_repo")
        
        # Create mock JWT and set Authorization header for all subsequent requests
        self.token = create_mock_jwt(self.user_id)
        self.client.headers.update({"Authorization": f"Bearer {self.token}"})
        self.client.headers.update({"X-User-ID": self.user_id})

        # Pre-create a session to be used in chat tasks
        self.session_id = None
        self._create_initial_session()

    def _create_initial_session(self):
        # FastAPI nests bodies if multiple dependencies define a body
        payload = {
            "session_request": {
                "user_id": self.user_id,
                "project_id": self.project_id,
                "repo_id": self.repo_id
            },
            "request": {
                "user_id": self.user_id,
                "project_id": self.project_id,
                "repo_id": self.repo_id,
                "query": "init",
                "think": False
            }
        }
        with self.client.post("sessions/", json=payload, catch_response=True) as response:
            if response.status_code == 200:
                data = response.json()
                self.session_id = data.get("session_id")
            else:
                response.failure(f"Failed to create initial session: {response.status_code}")

# Import task sets at the bottom to avoid circular imports if they need to import ChatbotUser
from tasks.chat_tasks import ChatTasks
from tasks.session_tasks import SessionTasks
from tasks.rate_limit_tasks import RateLimitTasks

class NormalUser(ChatbotUser):
    """Simulates a normal user interacting with the system."""
    tasks = {ChatTasks: 3, SessionTasks: 1}
    weight = 10

class AbusiveUser(ChatbotUser):
    """Simulates a user trying to trigger rate limits."""
    tasks = {RateLimitTasks: 1}
    weight = 1

# If rate limiting is disabled, we shouldn't run the AbusiveUser because it will just DDoS the server
if os.getenv("ENABLE_RATE_LIMIT", "true").lower() == "false":
    AbusiveUser.weight = 0
