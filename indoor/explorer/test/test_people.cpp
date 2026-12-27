#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "explorer/people.hpp"
#include "rooms.hpp"

using namespace explorer;
using explorer::testing::room;
using explorer::testing::wall;

namespace {

/// Somebody who lies on the floor, from one end to the other, 50 cm wide.
struct Body {
  Point feet, head;
  Point middle() const { return 0.5 * (feet + head); }
};

const Body kPerson{{6.0, 3.2}, {6.0, 4.8}};

Sighting seen_from(const Pose& robot, const Body& body, double score = 0.7, const Point& off = Point::Zero()) {
  Sighting seen{score, {}};
  const Point along = body.head - body.feet, across = 0.25 * Point(-along.y(), along.x()).normalized();
  for (double share = 0.0; share <= 1.0; share += 0.05) {
    for (const double side : {-1.0, 0.0, 1.0}) {
      seen.points.push_back(robot.inverse() * (body.feet + share * along + side * across + off));
    }
  }
  return seen;
}

/// Looks on the way from one place to another, one every 25 cm, always ahead. All of `bodies` are found every time.
std::vector<Look> walk(const Point& from, const Point& to, const std::vector<Body>& bodies, double noise = 0.0,
                       double score = 0.7) {
  std::mt19937 random(1);
  std::normal_distribution<double> error(0.0, noise > 0.0 ? noise : 1.0);
  const Point way = to - from;
  std::vector<Look> looks;
  for (double gone = 0.0; gone <= way.norm(); gone += 0.25) {
    const Point here = from + gone * way.normalized();
    Look look{{here.x(), here.y(), std::atan2(way.y(), way.x())}, {}};
    for (const Body& body : bodies) {
      const Point off = noise > 0.0 ? Point(error(random), error(random)) : Point(0.0, 0.0);
      look.seen.push_back(seen_from(look.robot, body, score, off));
    }
    looks.push_back(look);
  }
  return looks;
}

/// Of the first one in a look only the part between two y is left.
void hide_all_but(Look& look, double from, double to) {
  std::vector<Point>& points = look.seen[0].points;
  const auto hidden = [&](const Point& p) { return (look.robot * p).y() < from || (look.robot * p).y() > to; };
  points.erase(std::remove_if(points.begin(), points.end(), hidden), points.end());
}

std::vector<Look> operator+(std::vector<Look> a, const std::vector<Look>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

}  // namespace

TEST(People, ManyLooksAtOnePersonShowOnePerson) {
  const std::vector<Person> found = find_people(room(10, 8), walk({1, 4}, {4.5, 4}, {kPerson}, 0.1), Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_TRUE(found[0].sure());
  EXPECT_LT((found[0].place - kPerson.middle()).norm(), 0.15);
  for (double y = 3.3; y < 4.7; y += 0.1) {  // from the feet to the head
    double nearest = 1e9;
    for (const Point& p : found[0].keep_out) nearest = std::min(nearest, (p - Point(6.0, y)).norm());
    EXPECT_LT(nearest, 0.3) << y;
  }
}

TEST(People, TwoInOnePictureAreTwo) {
  const Body beside{{6.7, 3.2}, {6.7, 4.8}};
  const std::vector<Person> found = find_people(room(10, 8), walk({1, 4}, {4.5, 4}, {kPerson, beside}, 0.1), Camera());
  ASSERT_EQ(found.size(), 2U);
  EXPECT_TRUE(found[0].sure() && found[1].sure());
  EXPECT_LT((found[0].place - kPerson.middle()).norm(), 0.15);
  EXPECT_LT((found[1].place - beside.middle()).norm(), 0.15);
}

TEST(People, TwoBoxesOnOnePersonAreOnePerson) {
  // Detectors do that: one box is around all of them, and one around their upper body only.
  std::vector<Look> looks = walk({1, 4}, {4.5, 4}, {kPerson}, 0.05) + walk({6, 0.5}, {6, 2}, {kPerson}, 0.05);
  for (Look& look : looks) {
    const Sighting all = look.seen[0];
    look.seen[0].score = 0.5;
    hide_all_but(look, 3.9, 4.8);
    look.seen.push_back(all);
  }
  const std::vector<Person> found = find_people(room(10, 8), looks, Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_TRUE(found[0].sure());
  EXPECT_LT((found[0].place - kPerson.middle()).norm(), 0.15);
}

TEST(People, WithoutDepthNobodyKnowsWhereTheyAre) {
  const std::vector<Look> seen = walk({1, 4}, {4.5, 4}, {kPerson}) + walk({6, 0.5}, {6, 2}, {kPerson});
  std::vector<Look> looks = seen;
  for (Look& look : looks) look.seen.push_back({0.8, {}});  // behind glass, or too far away for the depth image
  const std::vector<Person> found = find_people(room(10, 8), looks, Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_DOUBLE_EQ(found[0].evidence, find_people(room(10, 8), seen, Camera())[0].evidence);
}

TEST(People, TwoPeopleAreNotThree) {
  // Two sit side by side, and now and then the detector draws a third box, which holds a part of both.
  const Body one{{5.7, 4.0}, {6.8, 4.0}}, other{{5.7, 4.7}, {6.8, 4.7}};
  std::vector<Look> looks = walk({1, 4}, {4.5, 4}, {one, other}, 0.05) + walk({6, 0.5}, {6, 2.5}, {one, other}, 0.05);
  for (std::size_t i = 0; i < looks.size(); i += 2) {
    looks[i].seen.push_back(seen_from(looks[i].robot, {{5.9, 4.3}, {6.9, 4.4}}, 0.8));
  }
  EXPECT_EQ(find_people(room(10, 8), looks, Camera()).size(), 2U);
}

TEST(People, TwoWhoLieSideBySideAreNotMixedUpWhenOnlyPartsOfThemAreSeen) {
  const Body beside{{6.8, 3.2}, {6.8, 4.8}};
  std::vector<Look> looks =
      walk({1, 4}, {4.5, 4}, {kPerson, beside}, 0.05) + walk({5, 1}, {6, 1.5}, {kPerson, beside}, 0.05);
  std::mt19937 random(2);
  std::uniform_real_distribution<double> share(0.0, 1.0);
  for (Look& look : looks) {
    for (Sighting& seen : look.seen) {  // one half of them, or the other one, or all
      const auto half = seen.points.begin() + static_cast<std::ptrdiff_t>(seen.points.size() / 2);
      const double part = share(random);
      if (part < 0.4) seen.points.erase(seen.points.begin(), half);
      if (part > 0.7) seen.points.erase(half, seen.points.end());
    }
    if (share(random) < 0.5) look.seen.erase(look.seen.begin() + (share(random) < 0.5 ? 0 : 1));  // often only one
  }
  const std::vector<Person> found = find_people(room(10, 8), looks, Camera());
  ASSERT_EQ(found.size(), 2U);
  const std::size_t first = found[0].place.x() < found[1].place.x() ? 0 : 1;
  EXPECT_LT((found[first].place - kPerson.middle()).norm(), 0.2);
  EXPECT_LT((found[1 - first].place - beside.middle()).norm(), 0.25);
}

TEST(People, OneWhoIsFirstSeenInTwoPartsIsOne) {
  std::vector<Look> looks = walk({1, 4}, {4.5, 4}, {kPerson});
  for (std::size_t i = 0; i < looks.size(); ++i) {
    if (i < 4) {
      i % 2 == 0 ? hide_all_but(looks[i], 3.2, 3.7) : hide_all_but(looks[i], 4.3, 4.8);
    } else {
      i % 2 == 0 ? hide_all_but(looks[i], 3.2, 4.2) : hide_all_but(looks[i], 3.8, 4.8);
    }
  }
  EXPECT_EQ(find_people(room(10, 8), {looks.begin(), looks.begin() + 4}, Camera()).size(), 2U);
  const std::vector<Person> found = find_people(room(10, 8), looks, Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_LT((found[0].place - kPerson.middle()).norm(), 0.15);
}

TEST(People, OneLookIsNotEnough) {
  const std::vector<Person> found = find_people(room(10, 8), walk({2, 4}, {2, 4}, {kPerson}), Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_FALSE(found[0].sure());
}

TEST(People, TheSameLookAgainSaysNothingNew) {
  std::vector<Look> looks;
  for (int i = 0; i < 50; ++i) looks = looks + walk({2, 4}, {2, 4}, {kPerson});
  const std::vector<Person> found = find_people(room(10, 8), looks, Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_FALSE(found[0].sure());
}

TEST(People, SwayingALittleIsNotAnotherView) {
  // The robot stands and looks at somebody all the time. Wherever that is, it is a single view.
  std::mt19937 random(4);
  std::normal_distribution<double> sway(0.0, 0.01);
  for (double angle = 0.0; angle < 2.0 * M_PI; angle += M_PI / 36.0) {
    for (const double away : {1.5, 2.4}) {
      const Point eye = kPerson.middle() + away * Point(std::cos(angle), std::sin(angle));
      std::vector<Look> looks;
      for (int i = 0; i < 30; ++i) {
        const Pose at{eye.x() + sway(random), eye.y() + sway(random), angle - M_PI};
        looks.push_back({at * Camera().mount.inverse(), {}});
        looks.back().seen.push_back(seen_from(looks.back().robot, kPerson));
      }
      const std::vector<Person> found = find_people(room(10, 8), looks, Camera());
      ASSERT_EQ(found.size(), 1U);
      EXPECT_FALSE(found[0].sure()) << angle << " rad, " << away << " m";
    }
  }
}

TEST(People, AnEmptyPictureFromFarAwaySaysNothing) {
  // From there the detector would hardly ever find somebody.
  const Body small{{8.8, 4.0}, {9.2, 4.0}};
  const std::vector<Look> seen = walk({6, 4}, {6, 4}, {small});
  const Look far{{9.0 - 5.8 - Camera().mount.x, 4.0, 0.0}, {}};
  const double before = find_people(room(10, 8), seen, Camera())[0].evidence;
  EXPECT_LE(find_people(room(10, 8), seen + std::vector<Look>{far}, Camera())[0].evidence, before);
}

TEST(People, WhatIsNotSeenAgainFromNearByIsNobody) {
  const std::vector<Look> looks = walk({1, 4}, {1.25, 4}, {kPerson}, 0.0, 0.55) + walk({1.5, 4}, {5, 4}, {});
  EXPECT_TRUE(find_people(room(10, 8), looks, Camera()).empty());
}

TEST(People, RememberInWhichViewsTheyHaveBeenSeen) {
  const std::vector<Person> found = find_people(
      room(10, 8), walk({3.5, 3.5}, {4.0, 3.5}, {kPerson}) + walk({5.6, 1.5}, {5.6, 1.6}, {kPerson}), Camera());
  ASSERT_EQ(found.size(), 1U);
  ASSERT_EQ(found[0].views.size(), 2U);
  EXPECT_TRUE(found[0].views[0].like({-2.9, 1.9}));  // from the left
  EXPECT_TRUE(found[0].views[1].like({-1.8, 2.1}));  // and from below
}

TEST(View, IsLikeAnotherFromAboutTheSamePlace) {
  const View view{0.3, 3.0};
  EXPECT_TRUE(view.like({0.4, 3.2}));
  EXPECT_FALSE(view.like({0.3, 1.5}));  // much nearer
  EXPECT_FALSE(view.like({1.2, 3.0}));  // from another side
  EXPECT_TRUE(View({-3.1, 3.0}).like({3.1, 3.0}));
  EXPECT_FALSE(view.like({0.9, 3.0}));      // 34 degrees round are enough,
  EXPECT_TRUE(view.like({0.9, 3.0}, 1.3));  // but not with a margin
}

TEST(People, CountForMoreWhenTheDetectorIsSure) {
  const auto evidence = [&](double score) {
    const std::vector<Person> found =
        find_people(room(10, 8), walk({1, 4}, {4.5, 4}, {kPerson}, 0.05, score), Camera());
    return found.empty() ? 0.0 : found[0].evidence;
  };
  EXPECT_EQ(evidence(0.15), 0.0);  // near by, the detector would be surer if this was a person
  EXPECT_GT(evidence(0.5), 0.0);
  EXPECT_GT(evidence(0.8), evidence(0.5) + 1.0);
}

TEST(People, AreFoundAlsoWhenOnlySomePicturesShowThem) {
  std::vector<Look> looks = walk({1, 4}, {4.5, 4}, {kPerson}) + walk({6, 0.5}, {6, 2}, {kPerson});
  for (std::size_t i = 0; i < looks.size(); ++i) {
    if (i % 4 != 1) looks[i].seen.clear();
  }
  const std::vector<Person> found = find_people(room(10, 8), looks, Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_TRUE(found[0].sure());
}

TEST(People, AreNotFoundWhereManyPicturesShowSomethingALittleLikeOne) {
  const std::vector<Look> looks =
      walk({1, 4}, {4.5, 4}, {kPerson}, 0.0, 0.42) + walk({6, 0.5}, {6, 2}, {kPerson}, 0.0, 0.42);
  EXPECT_TRUE(find_people(room(10, 8), looks, Camera()).empty());
}

TEST(People, APartOfSomebodyDoesNotSpeakAgainstThem) {
  // The detector is sure of them from two sides. Then the robot stands right beside them, and sees only their legs.
  std::vector<Look> looks = walk({2, 4}, {3.5, 4}, {kPerson}) + walk({6, 0.5}, {6, 1.0}, {kPerson});
  const double before = find_people(room(10, 8), looks, Camera())[0].evidence;
  for (double y = 2.6; y < 3.4; y += 0.1) {
    const Pose robot{4.7, y, 0.0};
    Look look{robot, {seen_from(robot, kPerson, 0.16)}};
    std::vector<Point>& points = look.seen[0].points;
    points.erase(std::remove_if(points.begin(), points.end(),
                                [&](const Point& p) { return !Camera().sees(robot * Camera().mount, robot * p); }),
                 points.end());
    ASSERT_FALSE(points.empty());
    looks.push_back(look);
  }
  const std::vector<Person> found = find_people(room(10, 8), looks, Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_GE(found[0].evidence, before - 0.01);
}

TEST(People, SomebodySeenOnlyInPartIsNotForgotten) {
  // at the edge of the picture, so the detector is not sure
  const Pose robot{4.9, 2.2, 0.0};
  Look look{robot, {seen_from(robot, kPerson, 0.2)}};
  std::vector<Point>& points = look.seen[0].points;
  points.erase(std::remove_if(points.begin(), points.end(), [](const Point& p) { return p.y() > 1.2; }), points.end());
  const std::vector<Person> found = find_people(room(10, 8), {look}, Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_FALSE(found[0].sure());
}

TEST(People, WhoCannotBeSeenIsNotMissed) {
  GridMap map = room(10, 8);
  wall(map, {7.0, 0.0}, {7.2, 8.0});
  // First past the person. Then along the other side of the wall, looking at it, and away from it.
  const std::vector<Look> looks =
      walk({1, 4}, {4.5, 4}, {kPerson}, 0.05) + walk({9.9, 4}, {7.7, 4}, {}) + walk({4.0, 4}, {1, 4}, {});
  const std::vector<Person> found = find_people(map, looks, Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_TRUE(found[0].sure());
}

TEST(People, WhoIsHalfHiddenIsNotMissedEither) {
  GridMap map = room(10, 8);
  wall(map, {5.0, 3.7}, {5.2, 8.0});  // from the left only the legs can be seen, and the middle
  const std::vector<Look> looks =
      walk({6.0, 0.5}, {6.0, 2.0}, {kPerson}, 0.05) + walk({1, 3.0}, {3.5, 3.0}, {}) + walk({1, 2.0}, {3.5, 2.3}, {});
  const std::vector<Person> found = find_people(map, looks, Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_TRUE(found[0].sure());
}

TEST(People, StandWhereTheNearestLooksHaveSeenThem) {
  std::vector<Look> looks = walk({1, 4}, {4.5, 4}, {kPerson});
  for (std::size_t i = 0; i < 4; ++i)
    looks[i].seen = {seen_from(looks[i].robot, kPerson, 0.7, {0.5, 0.0})};  // from far away
  const std::vector<Person> found = find_people(room(10, 8), looks, Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_LT((found[0].place - kPerson.middle()).norm(), 0.12);
}

TEST(People, AreNotForgottenInPartWhenTheRobotIsTooNearToSeeAllOfThem) {
  // Somebody lies along the way. From near by, only what is more than 1.3 m ahead of the robot is in the picture.
  const Body along{{4.0, 4.0}, {5.7, 4.0}};
  std::vector<Look> looks = walk({0.5, 4}, {3.4, 4}, {along});
  for (Look& look : looks) {
    std::vector<Point>& points = look.seen[0].points;
    points.erase(std::remove_if(points.begin(), points.end(), [](const Point& p) { return p.x() < 1.3; }),
                 points.end());
  }
  const std::vector<Person> found = find_people(room(10, 8), looks, Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_LT((found[0].place - along.middle()).norm(), 0.15);
  double feet = 1e9;
  for (const Point& p : found[0].keep_out) feet = std::min(feet, p.x());
  EXPECT_LT(feet, 4.0);
}

TEST(People, LieSomewhereAlsoWhenEveryPictureShowsAnotherPart) {
  std::vector<Look> looks = walk({1, 4}, {4.5, 4}, {kPerson});
  for (std::size_t i = 0; i < looks.size(); ++i) {
    const double from = 3.2 + 0.2 * static_cast<double>(i % 8);
    hide_all_but(looks[i], from, from + 0.2);
  }
  const std::vector<Person> found = find_people(room(10, 8), looks, Camera());
  ASSERT_EQ(found.size(), 1U);
  for (double y = 3.3; y < 4.8; y += 0.2) {  // the robot has to keep away from all of them
    double nearest = 1e9;
    for (const Point& p : found[0].keep_out) nearest = std::min(nearest, (p - Point(6.0, y)).norm());
    EXPECT_LT(nearest, 0.2) << y;
  }
}

TEST(People, WantTheRobotToKeepAway) {
  const auto nearest_to_robot = [](const Person& person) {
    double nearest = 1e9;
    for (const Point& p : person.keep_out) nearest = std::min(nearest, p.x());
    return nearest;
  };
  const std::vector<Person> maybe = find_people(room(10, 8), walk({3, 4}, {3, 4}, {kPerson}), Camera());
  ASSERT_EQ(maybe.size(), 1U);
  EXPECT_FALSE(maybe[0].sure());
  EXPECT_NEAR(nearest_to_robot(maybe[0]), 5.75, 0.06);  // or it could not get round them, to look from the other side
  const std::vector<Person> found = find_people(room(10, 8), walk({1, 4}, {4.5, 4}, {kPerson}), Camera());
  ASSERT_EQ(found.size(), 1U);
  EXPECT_TRUE(found[0].sure());
  const double nearest = nearest_to_robot(found[0]);
  EXPECT_NEAR(nearest, 5.75 - 0.15, 0.06);
}

TEST(People, AreListedInTheOrderInWhichTheyWereSeen) {
  const Body other{{3.0, 6.0}, {4.5, 6.0}};
  const std::vector<Look> looks = walk({1, 4}, {4.5, 4}, {kPerson}) + walk({3.8, 1.0}, {3.8, 4.5}, {other});
  const std::vector<Person> found = find_people(room(10, 8), looks, Camera());
  ASSERT_EQ(found.size(), 2U);
  EXPECT_LT((found[0].place - kPerson.middle()).norm(), 0.15);
  EXPECT_LT((found[1].place - other.middle()).norm(), 0.15);
}
