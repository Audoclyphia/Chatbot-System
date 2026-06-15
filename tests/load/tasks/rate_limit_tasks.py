import time
from locust import TaskSet, task, constant

class RateLimitTasks(TaskSet):
    wait_time = constant(0.1)  # Fire requests rapidly to hit rate limit (10 per minute)

    @task
    def test_rate_limit(self):
        """Blast the /chat/stream endpoint to trigger a 429 Too Many Requests."""
        if not self.user.session_id:
            return

        payload = {
            "query": "Rate limit test query",
            "user_id": self.user.user_id,
            "project_id": self.user.project_id,
            "repo_id": self.user.repo_id,
            "session_id": self.user.session_id,
            "think": False
        }

        with self.client.post("chat/stream", json=payload, catch_response=True) as response:
            if response.status_code == 429:
                # Successfully hit the rate limit, which is what we want to verify!
                response.success()
                # Pause a bit so we don't spam 429s indefinitely, let's wait until reset
                time.sleep(10)
            elif response.status_code == 200:
                # Not rate limited yet
                pass
            else:
                response.failure(f"Unexpected status: {response.status_code}")
