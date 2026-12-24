#pragma once
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

// Verify the same textured patches against a fixed image. Independent of
// the lifetimes of the feature IDs used for triangulation. Never follow a
// rolling reference: small translations would accumulate unnoticed.
class StillImageCheck {
    cv::Mat anchor;
    std::vector<cv::Point2f> corners;
    double began = -1, last = -1, retryAt = -1, lastGood = -1;
    int goodFrames = 0, compared = 0;

    bool compare(const cv::Mat &gray) {
        std::vector<cv::Point2f> tracked;
        std::vector<unsigned char> ok;
        std::vector<float> errors;
        cv::calcOpticalFlowPyrLK(anchor, gray, corners, tracked, ok, errors, cv::Size(31,31), 0,
            cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 8, .01), 0, 1.e-5);
        std::array<int,9> cells{};
        int close = 0, tight = 0;
        for (size_t i=0; i<corners.size(); ++i) {
            if (!ok[i] || !std::isfinite(errors[i]) || errors[i] > 10) continue;
            const double shift = cv::norm(tracked[i]-corners[i]) * 960.0 / gray.cols;
            if (!std::isfinite(shift) || shift > .65) continue;
            ++close;
            if (shift <= .35) ++tight;
            const int x = int(3*corners[i].x/gray.cols), y = int(3*corners[i].y/gray.rows);
            ++cells[y*3+x];
        }
        lastClose=close;
        lastTight=tight;
        lastRegions=std::count_if(cells.begin(), cells.end(), [](int n){ return n>=3; });
        // Failed tracks count against both fractions. Require broad support
        // even when a small, strongly textured object dominates the image.
        return close >= 32 && close*4 >= int(corners.size())*3 &&
            tight*2 >= int(corners.size()) &&
            lastRegions >= 4;
    }
public:
    int lastClose=0, lastTight=0, lastRegions=0;
    int count() const { return int(corners.size()); }
    bool update(double t, const cv::Mat &gray) {
        if (!std::isfinite(t) || gray.cols<64 || gray.rows<64 || gray.type()!=CV_8UC1 || t<=last ||
                t-last>.35 || (!anchor.empty() && gray.size()!=anchor.size())) {
            anchor.release();
            retryAt = -1;
        }
        if (!std::isfinite(t) || gray.cols<64 || gray.rows<64 || gray.type()!=CV_8UC1 || t<=last) return false;
        last=t;
        if (t<retryAt) return false;
        cv::Mat filtered;
        cv::GaussianBlur(gray, filtered, cv::Size(5,5), 1.1);
        if (anchor.empty()) {
            // A global quality floor avoids seeding noise in every blank tile.
            // Retain broad support and cap the number of corners per region.
            retryAt=t+.25;
            corners.clear();
            lastClose=lastTight=lastRegions=0;
            std::vector<cv::Point2f> points;
            // Rank a wider set in dim scenes. Only the strongest 48 can
            // vote, and every failed match counts against the hold.
            cv::goodFeaturesToTrack(filtered,points,256,.0005,9);
            std::array<int,9> budget{};
            for(const auto &p:points) {
                const int cell=int(3*p.y/gray.rows)*3+int(3*p.x/gray.cols);
                if (budget[cell]++ < 16) corners.push_back(p);
                if (corners.size()==48) break;
            }
            if (corners.size()>=32) {
                anchor=filtered;
                began=lastGood=t;
                goodFrames=compared=0;
                retryAt=t;
            }
            return false;
        }
        ++compared;
        if (!compare(filtered)) {
            // A noisy image has no vote. Brief dropouts may keep the SAME
            // reference for the next comparison but never certify rest.
            if (t-lastGood>.20 || lastClose*2<int(corners.size())) {
                anchor.release();
                retryAt=t+.20;
            }
            return false;
        }
        lastGood=t;
        ++goodFrames;
        return t-began>=1.5 && goodFrames>=8 && goodFrames*4>=compared*3;
    }
};
