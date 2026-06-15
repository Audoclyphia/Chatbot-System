import json
import time
from locust import TaskSet, task

class ChatTasks(TaskSet):
    @task(3)
    def test_chat_stream(self):
        """Test the streaming chat endpoint."""
        if not self.user.session_id:
            return

        payload = {
            "query": "Hello, this is a load test query.",
            "user_id": self.user.user_id,
            "project_id": self.user.project_id,
            "repo_id": self.user.repo_id,
            "session_id": self.user.session_id,
            "think": False
        }

        # Use a stream request to properly measure TTFB and total time
        start_time = time.time()
        with self.client.post("chat/stream", json=payload, stream=True, catch_response=True) as response:
            if response.status_code == 200:
                first_byte_time = None
                total_chunks = 0
                for line in response.iter_lines():
                    if line:
                        if first_byte_time is None:
                            first_byte_time = time.time() - start_time
                        total_chunks += 1
                
                total_time = time.time() - start_time
                # We can fire custom events for TTFB if we want, but total_time is captured by Locust automatically
                if first_byte_time is not None:
                    # Fire custom event to track TTFB
                    self.user.environment.events.request.fire(
                        request_type="POST",
                        name="/chat/stream (TTFB)",
                        response_time=first_byte_time * 1000,
                        response_length=0,
                        exception=None,
                    )
            elif response.status_code == 429:
                response.failure("Rate limited on /chat/stream")
            else:
                response.failure(f"Failed with status code: {response.status_code}")

    @task(1)
    def test_get_history(self):
        """Test retrieving chat history."""
        if not self.user.session_id:
            return
            
        with self.client.get(f"chat/session/{self.user.session_id}/history", catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"Failed to get history: {response.status_code}")
