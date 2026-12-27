# One pooled feature vector of a jepa.cpp encoder.
std_msgs/Header header  # copied from the image it was computed from (the newest one, for a video model)
string model            # general.name of the GGUF
string pooling          # mean | cls | lewm
float32[] data
