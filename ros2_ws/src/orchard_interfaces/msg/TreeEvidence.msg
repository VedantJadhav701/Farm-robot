# System 1 output for one tree: what the cameras saw (no ground truth, ever).
std_msgs/Header header
string track_id                 # perception track (stable while the tree is in view)
geometry_msgs/Point trunk_base  # 3-D trunk base in header.frame_id (map or base_link)
float32 trunk_confidence
bool base_visible               # trunk base directly seen (not inferred under foliage)
uint16 fruit_count              # pomegranate fruit linked to this trunk
float32 fruit_confidence        # best fruit detection confidence
float32 species_confidence      # pomegranate identity confidence
