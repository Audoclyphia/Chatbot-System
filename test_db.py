import os
import sys
from supabase import create_client

url = "https://mjanvfmtpeeommlgkcov.supabase.co"
key = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Im1qYW52Zm10cGVlb21tbGdrY292Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzE3NjM3NjYsImV4cCI6MjA4NzMzOTc2Nn0.Su-rmT_l8waMqxg8_F6QRreGBSo1kRIDoNFZcaKhVp4"

client = create_client(url, key)

try:
    res = client.table("chatbot_sessions").select("*").limit(1).execute()
    print("SUCCESS:", res.data)
except Exception as e:
    print("ERROR:", e)
