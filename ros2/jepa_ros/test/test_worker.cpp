#include <gtest/gtest.h>

#include <future>
#include <vector>

#include "worker.hpp"

TEST(Worker, KeepsOnlyTheNewestWaitingJobAndRefusesOffersWhenBusy) {
    jepa_ros::Worker worker;
    std::promise<void> started, release, done;
    std::vector<int> ran;
    worker.replace([&] { started.set_value(); release.get_future().wait(); ran.push_back(1); });
    started.get_future().wait();
    EXPECT_FALSE(worker.offer([&] { ran.push_back(100); }));
    worker.replace([&] { ran.push_back(2); });   // stale by the time the worker is free
    worker.replace([&] { ran.push_back(3); done.set_value(); });
    EXPECT_FALSE(worker.offer([&] { ran.push_back(100); }));
    release.set_value();
    done.get_future().wait();
    EXPECT_EQ(ran, (std::vector<int>{1, 3}));
}

TEST(Worker, RunsAnOfferWhenIdleAndJoinsOnDestruction) {
    bool ran = false;
    {
        jepa_ros::Worker worker;
        std::promise<void> started;
        EXPECT_TRUE(worker.offer([&] { started.set_value(); std::this_thread::sleep_for(std::chrono::milliseconds(20)); ran = true; }));
        started.get_future().wait();
    }
    EXPECT_TRUE(ran);
}
