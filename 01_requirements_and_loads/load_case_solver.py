import json
import numpy as np
import pandas as pd

G = 9.81

def load_params(filepath="01_requirements_and_loads/vehicle_params.json"):
    with open(filepath, "r") as f:
        return json.load(f)

def compute_contact_patch_forces(veh, lc):
    """Calculates 3D tire contact patch forces [Fx, Fy, Fz] on the Front-Right wheel."""
    m = veh["total_mass_kg"]
    L = veh["wheelbase_m"]
    tf = veh["front_track_m"]
    h_cg = veh["cg_height_m"]
    w_f = veh["front_weight_dist"]
    
    v_ms = lc["speed_kph"] / 3.6
    q = 0.5 * veh["air_density_kg_m3"] * (v_ms ** 2)
    
    # Total aerodynamic downforce (acts downward, +magnitude) & drag
    f_down_total = q * veh["cl_a_m2"]
    f_drag = q * veh["cd_a_m2"]
    f_down_front = f_down_total * veh["aero_front_balance"]
    
    # Static + Aero + Vertical Acceleration (kerb) normal load on front axle
    fz_front_axle = (m * G * w_f * lc["az_g"]) + f_down_front
    
    # Longitudinal weight transfer (braking ax < 0 increases front load)
    # Note: Drag also pitches weight slightly, simplified here to inertial transfer
    dfz_long = -(m * lc["ax_g"] * G * h_cg) / L
    fz_front_total = fz_front_axle + dfz_long
    
    # Lateral weight transfer across front axle (left turn ay > 0 loads right wheel)
    # Simplified front roll stiffness distribution assumed proportional to front weight dist
    dfz_lat_front = (m * lc["ay_g"] * G * h_cg / tf) * w_f
    
    # Normal force pushing UP on the Front-Right tire (+Z)
    fz_fr = max(0.0, 0.5 * fz_front_total + dfz_lat_front)
    
    # Longitudinal & Lateral tire forces proportional to vertical load share
    # Total vehicle vertical load
    fz_car_total = (m * G * lc["az_g"]) + f_down_total
    load_share = fz_fr / fz_car_total
    
    fx_fr = (m * lc["ax_g"] * G - f_drag) * load_share
    fy_fr = (m * lc["ay_g"] * G) * load_share
    
    return np.array([fx_fr, fy_fr, fz_fr])

def build_equilibrium_matrix(hp):
    """Builds the 6x6 statics matrix [A] mapping link axial forces to wheel center forces/moments."""
    r_wc = np.array(hp["wheel_center"])
    
    # Define the 6 links: (upright_point_key, chassis_point_key)
    links = [
        ("upper_wishbone_upright", "upper_wishbone_chassis_fore"),
        ("upper_wishbone_upright", "upper_wishbone_chassis_aft"),
        ("lower_wishbone_upright", "lower_wishbone_chassis_fore"),
        ("lower_wishbone_upright", "lower_wishbone_chassis_aft"),
        ("track_rod_upright", "track_rod_chassis"),
        ("pushrod_upright", "pushrod_chassis"),
    ]
    
    A = np.zeros((6, 6))
    link_names = [
        "UWB_Fore", "UWB_Aft", "LWB_Fore", "LWB_Aft", "Track_Rod", "Pushrod"
    ]
    
    for idx, (u_key, c_key) in enumerate(links):
        p_u = np.array(hp[u_key])
        p_c = np.array(hp[c_key])
        
        # Unit vector pointing from upright pickup toward chassis pickup (Tension > 0)
        vec = p_c - p_u
        u_hat = vec / np.linalg.norm(vec)
        
        # Moment arm from wheel center to upright pickup
        r_arm = p_u - r_wc
        moment = np.cross(r_arm, u_hat)
        
        A[0:3, idx] = u_hat
        A[3:6, idx] = moment
        
    return A, link_names

def main():
    params = load_params()
    veh = params["vehicle"]
    hp = params["hardpoints_front_right_m"]
    
    A, link_names = build_equilibrium_matrix(hp)
    r_cp = np.array(hp["contact_patch"])
    r_wc = np.array(hp["wheel_center"])
    
    results = []
    
    for lc_name, lc_data in params["load_cases"].items():
        f_tire = compute_contact_patch_forces(veh, lc_data)
        m_tire = np.cross(r_cp - r_wc, f_tire)
        
        # External wrench vector [Fx, Fy, Fz, Mx, My, Mz]
        W_ext = np.concatenate([f_tire, m_tire])
        
        # Solve [A]{F_links} = -{W_ext}
        f_links = np.linalg.solve(A, -W_ext)
        
        # Sanity check: Residual must be ~0
        residual = np.linalg.norm(A @ f_links + W_ext)
        assert residual < 1e-6, f"Equilibrium failed for {lc_name}: residual={residual}"
        
        row = {
            "Load_Case": lc_name,
            "Tire_Fx_N": round(f_tire[0], 1),
            "Tire_Fy_N": round(f_tire[1], 1),
            "Tire_Fz_N": round(f_tire[2], 1),
        }
        for name, val in zip(link_names, f_links):
            row[f"{name}_N"] = round(val, 1)
        results.append(row)
        
    df = pd.DataFrame(results)
    output_path = "01_requirements_and_loads/load_cases_output.csv"
    df.to_csv(output_path, index=False)
    print("Load cases successfully solved and saved:\n")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()