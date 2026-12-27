#include <gtest/gtest.h>

#include "image.hpp"

using sensor_msgs::msg::Image;
using Bytes = std::vector<uint8_t>;

// 2 x 2 pixels; 99 is row padding and must not show up.
static Image make(const char * encoding, uint32_t step, Bytes data) {
    Image m;
    m.encoding = encoding; m.width = 2; m.height = 2; m.step = step; m.data = std::move(data);
    return m;
}

TEST(Image, ConvertsAndDropsRowPadding) {
    const Bytes rgb = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const Image cases[] = {
        make("rgb8", 6, rgb),
        make("rgb8", 8, {1, 2, 3, 4, 5, 6, 99, 99, 7, 8, 9, 10, 11, 12, 99, 99}),
        make("bgr8", 7, {3, 2, 1, 6, 5, 4, 99, 9, 8, 7, 12, 11, 10, 99}),
    };
    for (const Image & m : cases) {
        EXPECT_EQ(jepa_ros::image_problem(m), "");
        EXPECT_EQ(jepa_ros::to_rgb(m), rgb);
    }
    const Image mono = make("mono8", 3, {1, 2, 99, 3, 4, 99});
    EXPECT_EQ(jepa_ros::image_problem(mono), "");
    EXPECT_EQ(jepa_ros::to_rgb(mono), (Bytes{1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4}));
}

TEST(Image, RefusesWhatItCannotRead) {
    EXPECT_NE(jepa_ros::image_problem(make("16UC1", 4, Bytes(8))), "");
    EXPECT_NE(jepa_ros::image_problem(make("rgba8", 8, Bytes(16))), "");
    EXPECT_NE(jepa_ros::image_problem(make("rgb8", 5, Bytes(12))), "");    // step < row
    EXPECT_NE(jepa_ros::image_problem(make("rgb8", 6, Bytes(11))), "");    // truncated
    EXPECT_NE(jepa_ros::image_problem(Image()), "");
    Image huge = make("rgb8", 2, Bytes(4));
    huge.width = 1431655766;                                               // width * 3 wraps to 2 in 32 bits
    EXPECT_NE(jepa_ros::image_problem(huge), "");
}
