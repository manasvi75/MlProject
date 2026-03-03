import json
import os
from datetime import datetime

class SmartAssistant:
    def __init__(self, data_file='activities.json'):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_path = os.path.join(self.base_dir, data_file)
        self.activities = self._load_data()

    def _load_data(self):
        if not os.path.exists(self.data_path):
            return []
        try:
            with open(self.data_path, 'r') as f:
                return json.load(f)
        except:
            return []

    def save_data(self):
        with open(self.data_path, 'w') as f:
            json.dump(self.activities, f, indent=4)

    def log_activity(self, date, steps, activity_type, duration, heart_rate):
        entry = {
            'date': date,
            'steps': int(steps),
            'type': activity_type,
            'duration': int(duration),
            'heart_rate': int(heart_rate),
            'timestamp': datetime.now().timestamp()
        }
        self.activities.append(entry)
        self.save_data()
        return entry

    def get_stats(self):
        if not self.activities:
            return None
        
        # Sort by date (assuming ISO format YYYY-MM-DD or similar, usually date strings work if consistent)
        # But let's just use the last few entries
        recent = self.activities[-7:]
        
        total_steps = sum(a['steps'] for a in recent)
        avg_hr = sum(a['heart_rate'] for a in recent) / len(recent)
        
        return {
            'total_steps_7d': total_steps,
            'avg_hr_7d': round(avg_hr, 1),
            'entries_count': len(recent)
        }

    def generate_insights(self):
        if not self.activities:
            return {
                'message': "Welcome to your specialized Smart Cardio Assistant! Log your first activity to get personalized insights.",
                'action': "Start by logging a simple walk or run."
            }
        
        last_entry = self.activities[-1]
        stats = self.get_stats()
        
        # Rule 1: Recovery
        if last_entry['heart_rate'] > 160:
            return {
                'message': "Your last session was intense! High intensity strengthens the heart, but recovery is key.",
                'action': "Recommendation: Today, aim for a light active recovery walk or yoga session."
            }
            
        # Rule 2: Sedentary
        if last_entry['steps'] < 5000:
            return {
                'message': "You were a bit sedentary yesterday. Movement is medicine for the heart.",
                'action': "Goal: Try to hit at least 8,000 steps today to get the blood flowing."
            }
            
        # Rule 3: Consistency Streak (Simple check for last 3 entries having decent activity)
        if len(self.activities) >= 3 and all(a['duration'] > 30 for a in self.activities[-3:]):
            return {
                'message': "You're on a roll! Consistency of 30+ mins daily creates lasting cardiovascular improvements.",
                'action': "Keep it up! Maybe try increasing intensity slightly next time."
            }
            
        # Default
        return {
            'message': "Steady progress is better than perfection.",
            'action': "Try to mix up your routine with different cardio types like Swimming or Cycling."
        }

    def generate_insight(self, row):
        """Generate a brief health insight based on a single patient record"""
        insights = []
        
        # Blood Pressure
        if row['ap_hi'] >= 140 or row['ap_lo'] >= 90:
            insights.append("Managing high blood pressure is critical.")
        elif row['ap_hi'] >= 130 or row['ap_lo'] >= 80:
            insights.append("Your blood pressure is slightly elevated.")
            
        # Cholesterol
        if row['cholesterol'] == 2:
            insights.append("Monitor your cholesterol intake.")
        elif row['cholesterol'] == 3:
            insights.append("High cholesterol is a significant risk factor.")
            
        # Glucose
        if row['gluc'] > 1:
            insights.append("Keep an eye on your blood sugar levels.")
            
        # Lifestyle
        if row['smoke'] == 1:
            insights.append("Quitting smoking significantly reduces cardio risk.")
        if row['active'] == 0:
            insights.append("Adding just 30 mins of daily activity can help.")

        if not insights:
            return "Your vitals look stable. Keep maintaining your healthy habits!"
            
        return " ".join(insights[:2]) # Return top two most relevant insights
