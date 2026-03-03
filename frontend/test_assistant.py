from smart_assistant import SmartAssistant
import os

# Clean up any existing test file
if os.path.exists('test_activities.json'):
    os.remove('test_activities.json')

# Initialize with test file
assist = SmartAssistant('test_activities.json')

# Test Log Activity
print("Logging activity...")
assist.log_activity('2026-01-31', 4000, 'Walking', 30, 80)
print("Activity logged.")

# Test Insights (Sedentary Rule)
# Steps = 4000 (<5000)
insight = assist.generate_insights()
print(f"Insight 1 (Exp: Sedentary): {insight['message']}")
assert "sedentary" in insight['message'].lower() or "hit" in insight['action'].lower()

# Test Log Activity (High Intensity)
assist.log_activity('2026-02-01', 10000, 'Running', 60, 165)

# Test Insights (Recovery Rule)
# Last HR = 165 (>160)
insight = assist.generate_insights()
print(f"Insight 2 (Exp: Recovery): {insight['message']}")
assert "intense" in insight['message'].lower()

print("Verification Passed!")

# Cleanup
if os.path.exists('test_activities.json'):
    os.remove('test_activities.json')
