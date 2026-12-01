# System 2 (pomegranate DSLM) decision for one crop. Single-use; expires in the safety node.
std_msgs/Header header
string crop_id                  # e.g. F01-R02-C0031
bool approved
float32 dose_ml
float32 confidence
string reason                   # short explanation shown to the operator
string model                    # e.g. pomegranate-dslm:1.5b-q8_0
