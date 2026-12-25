// ============================================================================
// Universal Robots UR7e (ISO 9409-1-50-4-M6) <-> AgileX Pika Gripper
// Parametric Adapter Flange (OpenSCAD source matching the generated STL)
//
// Pika Gripper dimensions extracted directly from `Pika Gripper模型外发.STEP`
// (M-D080-950006-A rear metal boss + M-D080-950002-C rear shell):
//   - Protruding boss OD = 40.00 mm, length past rear housing = 6.50 mm
//   - Anti-rotation D-flat at Y = +18.00 mm (with R=6.00 fillets at (±7.2111, 12.00)),
//     extending 6.00 mm from boss tip
//   - 4x radial M3 threaded holes at 2.50 mm from boss tip, angles 45/135/225/315 deg
//
// UR7e Tool Flange (ISO 9409-1-50-4-M6):
//   - PCD = 50.00 mm, 4x M6 (max engagement into UR flange <= 8.0 mm!)
//   - Centering bore = Ø31.5 H7 -> adapter pilot Ø31.20 mm x 3.00 mm tall
//   - Optional Ø6 dowel pin -> 4x blind Ø6.4 x 5.5 mm clearance pockets at 45/135/225/315 deg
// ============================================================================

$fn = 96;

// --- Tunable 3D-print clearance (radial) ---
clearance      = 0.15;   // 0.15 mm radial (0.30 mm diametral) for FDM/SLS/SLA

// --- Overall dimensions (mm) ---
od_base        = 66.0;
z_pilot        = 3.0;    // Protrudes below Z=0 into UR7e Ø31.5 H7 bore
pilot_chamf    = 0.6;
d_pilot        = 31.2;
d_center_bore  = 16.0;

z_m6_ledge     = 4.5;    // Thickness under M6 head (M6x10 -> 5.5mm engage; M6x12 -> 7.5mm <= 8mm)
z_dowel_depth  = 5.5;
z_pad_bot      = 10.0;   // Start of 4 flat M3 seating pads
z_socket_floor = 11.0;   // Pika boss tip seats here (0.5mm above M6 head at Z=10.5)
z_m3_axis      = 13.5;   // 11.0 + 2.50 mm exact from Pika boss tip
z_top          = 17.0;   // Socket depth = 6.00 mm (0.50mm gap before Pika plastic housing)

// --- UR7e ISO 9409-1-50-4-M6 ---
pcd_ur         = 50.0;
d_m6_thru      = 6.5;
d_m6_cb        = 10.6;
d_dowel        = 6.4;

// --- Pika Gripper Socket ---
r_socket       = 20.0 + clearance;   // 20.15 mm
y_dflat        = 18.0 + clearance;   // 18.15 mm
fillet_cx      = 7.21110255;         // sqrt(14^2 - 12^2)
fillet_cy      = 12.0;
r_fillet       = 6.0 + clearance;    // 6.15 mm

// --- 4x Radial M3 Locking Screws ---
d_flat_pad     = 28.5;               // Radial wall = 28.5 - 20.15 = 8.35 mm -> use M3x14 (or M3x12) SHCS
d_m3_thru      = 3.4;

module pika_socket_2d() {
    // Exact D-flat socket with tangent fillets at (±7.2111, 12.0)
    intersection() {
        circle(r = r_socket);
        // Replace top cap above y_dflat with tangent-filleted flat
        union() {
            // Everything below fillet_cy
            translate([-r_socket - 1, -r_socket - 1])
                square([2 * (r_socket + 1), r_socket + 1 + fillet_cy]);
            // Rounded top bounded by y_dflat and tangent fillets
            hull() {
                translate([ fillet_cx, fillet_cy]) circle(r = r_fillet);
                translate([-fillet_cx, fillet_cy]) circle(r = r_fillet);
                translate([ fillet_cx, fillet_cy - 5]) circle(r = r_fillet);
                translate([-fillet_cx, fillet_cy - 5]) circle(r = r_fillet);
            }
        }
    }
}

module adapter_flange() {
    difference() {
        union() {
            // 1. Centering pilot boss (Z = -3.0 .. 0.0) with 45° chamfer
            translate([0, 0, -z_pilot])
                cylinder(d1 = d_pilot - 2 * pilot_chamf, d2 = d_pilot, h = pilot_chamf);
            translate([0, 0, -z_pilot + pilot_chamf])
                cylinder(d = d_pilot, h = z_pilot - pilot_chamf + 0.01);

            // 2. Main base cylinder (Z = 0.0 .. 10.0)
            cylinder(d = od_base, h = z_pad_bot);

            // 3. Upper collar with 4 flat M3 seating pads (Z = 10.0 .. 17.0)
            translate([0, 0, z_pad_bot])
                linear_extrude(height = z_top - z_pad_bot)
                    intersection() {
                        circle(d = od_base);
                        rotate([0, 0, 45])
                            square([2 * d_flat_pad, 2 * d_flat_pad], center = true);
                    }
        }

        // A. Center through-hole
        translate([0, 0, -z_pilot - 1])
            cylinder(d = d_center_bore, h = z_top + z_pilot + 2);

        // B. Pika Gripper D-flat socket (Z = 11.0 .. 17.0)
        translate([0, 0, z_socket_floor])
            linear_extrude(height = z_top - z_socket_floor + 1)
                pika_socket_2d();

        // C. 4x UR7e M6 bolt holes + counterbores at 0/90/180/270 deg
        for (a = [0, 90, 180, 270]) {
            rotate([0, 0, a]) translate([pcd_ur / 2, 0, 0]) {
                translate([0, 0, -1])
                    cylinder(d = d_m6_thru, h = z_m6_ledge + 2);
                translate([0, 0, z_m6_ledge])
                    cylinder(d = d_m6_cb, h = z_top - z_m6_ledge + 1);
            }
        }

        // D. 4x UR7e Ø6 dowel-pin clearance pockets at 45/135/225/315 deg
        for (a = [45, 135, 225, 315]) {
            rotate([0, 0, a]) translate([pcd_ur / 2, 0, -1])
                cylinder(d = d_dowel, h = z_dowel_depth + 1);
        }

        // E. 4x Radial M3 locking screw holes at 45/135/225/315 deg, Z = 13.5 mm
        for (a = [45, 135, 225, 315]) {
            rotate([0, 0, a])
                translate([0, 0, z_m3_axis])
                    rotate([0, 90, 0])
                        cylinder(d = d_m3_thru, h = od_base / 2 + 2);
        }
    }
}

adapter_flange();
