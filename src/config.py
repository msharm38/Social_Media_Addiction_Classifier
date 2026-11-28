from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT/"data"/"social_media_addiction_mental_wellbeing.csv"
FIGURES_DIR = ROOT/"results"/ "figures" # place for results 

# Columns
TARGET = "Addiction_Level"     # text label we predict

# Every dataset column except User_ID (identifier) and the target.
ALL_FEATURES = [
    "Age", "Gender", "Occupation", "Relationship_Status",
    "Primary_Platform", "Daily_Usage_Hours", "Platforms_Used_Count",
    "Posts_Per_Week", "Late_Night_Usage", "First_Check_Morning",
    "Notifications_Per_Day", "FOMO_Score", "Social_Comparison_Score", 
    "Validation_Seeking_Score", "Anxiety_Score", "Depression_Score", 
    "Loneliness_Score", "Self_Esteem_Score", "Scroll_Without_Purpose", 
    "Tried_To_Cut_Back", "Failed_To_Cut_Back", "Sleep_Quality_Score", 
    "Sleep_Hours", "Productivity_Loss_Score", "Offline_Relationship_Quality", 
    "Physical_Activity_Hrs_Week", "Screen_Free_Time_Hrs", "Mental_Wellbeing_Score",
]

# Text labels
LEVEL_ORDER = ["Low", "Moderate", "High", "Severe"]

# Split
TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_ITER = 3000