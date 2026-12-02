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
string last_result_crop_id      # crop of the most recently finished pour
string last_result              # COMPLETED / PUMP_FAULT / ABORTED_G1 / ABORTED_G2 / ABORTED_TIMEOUT / ABORTED_ESTOP
float32 last_delivered_ml       # flow-meter volume delivered in that pour
