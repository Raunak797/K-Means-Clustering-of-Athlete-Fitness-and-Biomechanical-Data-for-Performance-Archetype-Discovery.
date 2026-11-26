"""
generate_dataset.py
-------------------
Generates a realistic synthetic athlete fitness, biomechanical,
and performance-trial dataset for SIH26046.

Features realistic physiological correlations and an independent
Expert Coach Talent Grade for post-clustering validation.
"""

import numpy as np
import pandas as pd
import os

def generate_athlete_dataset(n_samples=3000, seed=42):
    np.random.seed(seed)
    
    # 5 underlying athletic archetypes:
    # 0: Speed & Sprint Specialist
    # 1: Aerobic Endurance Specialist
    # 2: Explosive Power & Strength Specialist
    # 3: All-Round Elite Performer
    # 4: Developing / Foundation Tier
    
    archetype_distribution = [0.22, 0.22, 0.20, 0.18, 0.18]
    archetypes = np.random.choice([0, 1, 2, 3, 4], size=n_samples, p=archetype_distribution)
    
    genders = np.random.choice(["Male", "Female"], size=n_samples, p=[0.55, 0.45])
    sports_list = ["Track & Field", "Football", "Basketball", "Field Hockey", "Badminton", "Rugby", "Cricket", "Swimming"]
    sports = np.random.choice(sports_list, size=n_samples, p=[0.18, 0.18, 0.14, 0.12, 0.10, 0.08, 0.10, 0.10])
    
    records = []
    
    first_names_m = ["Aarav", "Rohan", "Vikram", "Kabir", "Arjun", "Aditya", "Dev", "Rahul", "Karan", "Siddharth", "Manish", "Varun", "Neeraj", "Lakshya", "Satwik", "Chirag", "Sunil", "Manpreet", "Hardik", "Prannoy"]
    first_names_f = ["Ananya", "Pooja", "Diya", "Rhea", "Isha", "Sneha", "Tanvi", "Sanya", "Kavya", "Meera", "PV", "Sania", "Mary", "Deepika", "Hima", "Dutee", "Lovlina", "Mirabai", "Vinesh", "Manu"]
    last_names = ["Sharma", "Verma", "Singh", "Patel", "Kumar", "Chopra", "Reddy", "Nair", "Das", "Banerjee", "Mehta", "Iyer", "Gill", "Sen", "Chhetri", "Punia", "Borgohain", "Phogat", "Bhaker", "Sindhu"]
    
    for i in range(n_samples):
        ath_id = f"ATH-{1000 + i + 1}"
        gender = genders[i]
        arch = archetypes[i]
        sport = sports[i]
        
        if gender == "Male":
            name = f"{np.random.choice(first_names_m)} {np.random.choice(last_names)}"
        else:
            name = f"{np.random.choice(first_names_f)} {np.random.choice(last_names)}"
        
        # Base demographics
        age = int(np.clip(np.random.normal(21.5, 3.2), 16, 32))
        
        # Gender scaling adjustments
        h_base = 180 if gender == "Male" else 168
        w_base = 76 if gender == "Male" else 62
        
        # Archetype adjustments for anthropometry
        if arch == 0:  # Speed
            height = np.random.normal(h_base, 5)
            weight = np.random.normal(w_base - 1, 6)
        elif arch == 1:  # Endurance
            height = np.random.normal(h_base - 2, 6)
            weight = np.random.normal(w_base - 6, 5)
        elif arch == 2:  # Power
            height = np.random.normal(h_base + 3, 7)
            weight = np.random.normal(w_base + 10, 8)
        elif arch == 3:  # All-Round Elite
            height = np.random.normal(h_base + 2, 5)
            weight = np.random.normal(w_base + 2, 6)
        else:  # Developing
            height = np.random.normal(h_base - 1, 6)
            weight = np.random.normal(w_base, 7)
            
        height = np.round(np.clip(height, 155, 208), 1)
        weight = np.round(np.clip(weight, 50, 115), 1)
        bmi = np.round(weight / ((height / 100) ** 2), 2)
        
        # 1. Fitness Features
        if arch == 0:  # Speed Dominant
            vo2_max = np.random.normal(53, 4)
            rhr = np.random.normal(55, 5)
            sprint_30m = np.random.normal(3.85, 0.12)
            vert_jump = np.random.normal(68, 5)
            broad_jump = np.random.normal(270, 12)
            pushups = np.random.normal(48, 7)
            situps = np.random.normal(52, 7)
            flexibility = np.random.normal(28, 5)
            reaction_time = np.random.normal(155, 12)
            endurance_score = np.random.normal(65, 6)
            
            # Biomechanical
            stride_len = np.random.normal(2.18, 0.08)
            stride_freq = np.random.normal(4.65, 0.18)
            ground_contact = np.random.normal(108, 8)
            knee_angle = np.random.normal(148, 5)
            hip_angle = np.random.normal(34, 4)
            joint_stability = np.random.normal(82, 5)
            body_balance = np.random.normal(80, 6)
            force_production = np.random.normal(36.5, 2.5)
            acceleration = np.random.normal(6.7, 0.35)
            deceleration = np.random.normal(5.2, 0.4)
            movement_eff = np.random.normal(84, 5)
            
            # Performance Trials
            time_100m = np.random.normal(10.75, 0.35)
            agility_score = np.random.normal(86, 5)
            endurance_trial = np.random.normal(65, 6)
            strength_trial = np.random.normal(78, 6)
            skill_score = np.random.normal(76, 7)
            
        elif arch == 1:  # Endurance Specialist
            vo2_max = np.random.normal(68, 4)
            rhr = np.random.normal(44, 4)
            sprint_30m = np.random.normal(4.45, 0.15)
            vert_jump = np.random.normal(48, 5)
            broad_jump = np.random.normal(220, 12)
            pushups = np.random.normal(42, 6)
            situps = np.random.normal(56, 6)
            flexibility = np.random.normal(34, 5)
            reaction_time = np.random.normal(195, 15)
            endurance_score = np.random.normal(91, 4)
            
            # Biomechanical
            stride_len = np.random.normal(1.75, 0.08)
            stride_freq = np.random.normal(3.45, 0.15)
            ground_contact = np.random.normal(172, 10)
            knee_angle = np.random.normal(158, 4)
            hip_angle = np.random.normal(24, 3)
            joint_stability = np.random.normal(86, 4)
            body_balance = np.random.normal(88, 5)
            force_production = np.random.normal(23.5, 2.0)
            acceleration = np.random.normal(4.4, 0.3)
            deceleration = np.random.normal(4.8, 0.35)
            movement_eff = np.random.normal(89, 4)
            
            # Performance Trials
            time_100m = np.random.normal(12.8, 0.4)
            agility_score = np.random.normal(68, 6)
            endurance_trial = np.random.normal(92, 4)
            strength_trial = np.random.normal(60, 6)
            skill_score = np.random.normal(75, 6)
            
        elif arch == 2:  # Explosive Power & Strength Specialist
            vo2_max = np.random.normal(48, 4)
            rhr = np.random.normal(58, 5)
            sprint_30m = np.random.normal(4.15, 0.14)
            vert_jump = np.random.normal(74, 5)
            broad_jump = np.random.normal(285, 12)
            pushups = np.random.normal(65, 6)
            situps = np.random.normal(58, 6)
            flexibility = np.random.normal(24, 5)
            reaction_time = np.random.normal(170, 14)
            endurance_score = np.random.normal(58, 6)
            
            # Biomechanical
            stride_len = np.random.normal(2.02, 0.09)
            stride_freq = np.random.normal(4.10, 0.15)
            ground_contact = np.random.normal(132, 9)
            knee_angle = np.random.normal(142, 5)
            hip_angle = np.random.normal(36, 4)
            joint_stability = np.random.normal(84, 5)
            body_balance = np.random.normal(79, 6)
            force_production = np.random.normal(39.0, 2.5)
            acceleration = np.random.normal(6.1, 0.35)
            deceleration = np.random.normal(5.8, 0.35)
            movement_eff = np.random.normal(79, 5)
            
            # Performance Trials
            time_100m = np.random.normal(11.5, 0.35)
            agility_score = np.random.normal(74, 6)
            endurance_trial = np.random.normal(59, 6)
            strength_trial = np.random.normal(92, 4)
            skill_score = np.random.normal(74, 6)
            
        elif arch == 3:  # All-Round Elite Performer
            vo2_max = np.random.normal(65, 4)
            rhr = np.random.normal(47, 4)
            sprint_30m = np.random.normal(3.90, 0.12)
            vert_jump = np.random.normal(72, 5)
            broad_jump = np.random.normal(280, 12)
            pushups = np.random.normal(62, 6)
            situps = np.random.normal(65, 5)
            flexibility = np.random.normal(35, 5)
            reaction_time = np.random.normal(148, 10)
            endurance_score = np.random.normal(89, 5)
            
            # Biomechanical
            stride_len = np.random.normal(2.14, 0.08)
            stride_freq = np.random.normal(4.50, 0.15)
            ground_contact = np.random.normal(110, 8)
            knee_angle = np.random.normal(146, 4)
            hip_angle = np.random.normal(32, 3)
            joint_stability = np.random.normal(92, 4)
            body_balance = np.random.normal(91, 4)
            force_production = np.random.normal(36.5, 2.2)
            acceleration = np.random.normal(6.6, 0.3)
            deceleration = np.random.normal(6.1, 0.3)
            movement_eff = np.random.normal(93, 3)
            
            # Performance Trials
            time_100m = np.random.normal(10.90, 0.3)
            agility_score = np.random.normal(91, 4)
            endurance_trial = np.random.normal(90, 4)
            strength_trial = np.random.normal(89, 4)
            skill_score = np.random.normal(89, 5)
            
        else:  # Developing / Foundation Tier
            vo2_max = np.random.normal(42, 4)
            rhr = np.random.normal(66, 5)
            sprint_30m = np.random.normal(4.75, 0.18)
            vert_jump = np.random.normal(42, 5)
            broad_jump = np.random.normal(205, 12)
            pushups = np.random.normal(30, 5)
            situps = np.random.normal(36, 6)
            flexibility = np.random.normal(19, 4)
            reaction_time = np.random.normal(220, 18)
            endurance_score = np.random.normal(46, 6)
            
            # Biomechanical
            stride_len = np.random.normal(1.68, 0.08)
            stride_freq = np.random.normal(3.35, 0.16)
            ground_contact = np.random.normal(190, 12)
            knee_angle = np.random.normal(136, 5)
            hip_angle = np.random.normal(22, 4)
            joint_stability = np.random.normal(62, 6)
            body_balance = np.random.normal(63, 6)
            force_production = np.random.normal(21.0, 2.2)
            acceleration = np.random.normal(4.1, 0.35)
            deceleration = np.random.normal(3.7, 0.35)
            movement_eff = np.random.normal(62, 6)
            
            # Performance Trials
            time_100m = np.random.normal(13.4, 0.45)
            agility_score = np.random.normal(54, 6)
            endurance_trial = np.random.normal(48, 6)
            strength_trial = np.random.normal(48, 6)
            skill_score = np.random.normal(55, 7)
            
        # Overall performance trial score (composite)
        overall_perf = 0.25 * agility_score + 0.25 * endurance_trial + 0.25 * strength_trial + 0.25 * skill_score
        
        # Expert Coach Talent Grade Assignment (Independent Ground Truth)
        # Coach evaluation incorporates trial performance, general athleticism, and coach impressions
        speed_norm = np.clip((5.0 - sprint_30m) / 1.3 * 100, 30, 99)
        composite_talent_metric = (
            0.30 * overall_perf +
            0.25 * movement_eff +
            0.25 * speed_norm +
            0.20 * (vo2_max / 75.0 * 100)
        )
        
        # Introduce deliberate coach subjectivity:
        # 6% overlooked gems (high performance, but graded C or D)
        # 5% overrated (lower performance, but graded A or B)
        luck_factor = np.random.rand()
        if luck_factor < 0.06 and arch in [0, 1, 2, 3]:
            # Overlooked talent / Hidden Gem
            coach_grade = np.random.choice(["C", "D"], p=[0.75, 0.25])
        elif luck_factor > 0.94 and arch == 4:
            # Overrated athlete
            coach_grade = np.random.choice(["A", "B"], p=[0.25, 0.75])
        else:
            if composite_talent_metric >= 82:
                coach_grade = "A"
            elif composite_talent_metric >= 71:
                coach_grade = "B"
            elif composite_talent_metric >= 59:
                coach_grade = "C"
            else:
                coach_grade = "D"
                
        # Position / Event assignment based on sport
        position_map = {
            "Track & Field": ["100m/200m Sprinter", "400m/800m Runner", "Long Jumper", "Decathlete"],
            "Football": ["Winger / Striker", "Central Midfielder", "Centre-Back", "Full-Back"],
            "Basketball": ["Point Guard", "Shooting Guard", "Small Forward", "Power Forward"],
            "Field Hockey": ["Forward", "Midfield Pivot", "Fullback", "Sweeper"],
            "Badminton": ["Singles Attacker", "Singles Defensive", "Doubles Front", "Doubles Rear"],
            "Rugby": ["Winger / Fullback", "Flanker", "Scrum-Half", "Centre"],
            "Cricket": ["Fast Bowler", "Top-Order Batter", "Spin Bowler", "All-Rounder / Wicket-Keeper"],
            "Swimming": ["Sprint Freestyler", "Distance Freestyler", "Butterfly Specialist", "Individual Medley"]
        }
        position = np.random.choice(position_map[sport])
        
        records.append({
            "Athlete_ID": ath_id,
            "Athlete_Name": name,
            "Gender": gender,
            "Age": age,
            "Sport": sport,
            "Position": position,
            "Height_cm": height,
            "Weight_kg": weight,
            "BMI": bmi,
            "VO2_Max": np.round(vo2_max, 1),
            "Resting_Heart_Rate": int(np.clip(rhr, 38, 85)),
            "Sprint_30m_s": np.round(sprint_30m, 2),
            "Vertical_Jump_cm": np.round(vert_jump, 1),
            "Broad_Jump_cm": np.round(broad_jump, 1),
            "Push_Ups_reps": int(np.clip(pushups, 15, 85)),
            "Sit_Ups_reps": int(np.clip(situps, 18, 90)),
            "Flexibility_cm": np.round(flexibility, 1),
            "Reaction_Time_ms": int(np.clip(reaction_time, 120, 310)),
            "Endurance_Score": np.round(np.clip(endurance_score, 30, 99), 1),
            
            # Biomechanical
            "Stride_Length_m": np.round(stride_len, 2),
            "Stride_Frequency_Hz": np.round(stride_freq, 2),
            "Ground_Contact_Time_ms": np.round(ground_contact, 1),
            "Knee_Angle_deg": np.round(knee_angle, 1),
            "Hip_Angle_deg": np.round(hip_angle, 1),
            "Joint_Stability": np.round(np.clip(joint_stability, 45, 99), 1),
            "Body_Balance": np.round(np.clip(body_balance, 45, 99), 1),
            "Force_Production_N_kg": np.round(force_production, 1),
            "Acceleration_m_s2": np.round(acceleration, 2),
            "Deceleration_m_s2": np.round(deceleration, 2),
            "Movement_Efficiency": np.round(np.clip(movement_eff, 45, 99), 1),
            
            # Performance Trial
            "Trial_100m_s": np.round(time_100m, 2),
            "Agility_Score": np.round(np.clip(agility_score, 35, 99), 1),
            "Endurance_Trial_Score": np.round(np.clip(endurance_trial, 35, 99), 1),
            "Strength_Trial_Score": np.round(np.clip(strength_trial, 35, 99), 1),
            "Skill_Score": np.round(np.clip(skill_score, 35, 99), 1),
            "Overall_Performance_Score": np.round(np.clip(overall_perf, 35, 99), 1),
            
            # Validation Target (DO NOT USE IN K-MEANS)
            "Coach_Talent_Grade": coach_grade
        })
        
    df = pd.DataFrame(records)
    
    # Introduce small realistic missingness (< 1%) for demonstrating robust imputation
    mask_miss = np.random.rand(n_samples) < 0.008
    df.loc[mask_miss, "Flexibility_cm"] = np.nan
    mask_miss_rhr = np.random.rand(n_samples) < 0.006
    df.loc[mask_miss_rhr, "Resting_Heart_Rate"] = np.nan
    
    return df

if __name__ == "__main__":
    os.makedirs(os.path.join("data", "raw"), exist_ok=True)
    df_athletes = generate_athlete_dataset(n_samples=3000, seed=42)
    output_path = os.path.join("data", "raw", "athlete_synthetic_dataset.csv")
    df_athletes.to_csv(output_path, index=False)
    print(f"Generated {len(df_athletes)} athlete records successfully at {output_path}")
    print("\nCoach Grade Distribution:\n", df_athletes["Coach_Talent_Grade"].value_counts())
