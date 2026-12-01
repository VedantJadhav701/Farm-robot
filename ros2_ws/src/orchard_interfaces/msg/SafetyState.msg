# Published by the safety node at a fixed rate. The cockpit only displays it.
std_msgs/Header header
string state                    # IDLE / ARM_ACTIVE / POURING / VERIFY_FLOW / ESTOP
string reason
int8 g1                         # gate status: -1 unknown, 0 fail, 1 pass
int8 g2
int8 g3
int8 g4
string pour_crop_id
float32 delivered_ml
uint32 trees_dosed
