from locust import TaskSet, task

class SessionTasks(TaskSet):
    @task(2)
    def test_create_session(self):
        """Test creating a new session."""
        payload = {
            "session_request": {
                "user_id": self.user.user_id,
                "project_id": self.user.project_id,
                "repo_id": self.user.repo_id
            },
            "request": {
                "user_id": self.user.user_id,
                "project_id": self.user.project_id,
                "repo_id": self.user.repo_id,
                "query": "init",
                "think": False
            }
        }
        with self.client.post("sessions/", json=payload, catch_response=True) as response:
            if response.status_code == 200:
                # Keep track of the latest created session
                data = response.json()
                self.user.session_id = data.get("session_id")
            else:
                response.failure(f"Failed to create session: {response.status_code}")

    @task(1)
    def test_get_sessions_by_user(self):
        """Test retrieving sessions for the user."""
        with self.client.get("sessions/user", catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"Failed to get sessions by user: {response.status_code}")

    @task(1)
    def test_get_sessions_by_project(self):
        """Test retrieving sessions by project."""
        with self.client.get(f"sessions/project/{self.user.project_id}", catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"Failed to get sessions by project: {response.status_code}")
