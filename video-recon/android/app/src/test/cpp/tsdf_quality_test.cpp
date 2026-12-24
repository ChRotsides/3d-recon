#include "tsdf.h"
#include <algorithm>
#include <cassert>
#include <iostream>

// A 2 m foreground panel occludes a 4 m wall. As the camera translates,
// background rays carve free space beside negative foreground voxels.
// Those sign changes must not turn into a curtain behind the panel.
static void silhouetteTest() {
    constexpr int w = 322, h = 182;
    const float k[4] = {260, 260, 160, 91}, r[9] = {1,0,0,0,1,0,0,0,1};
    std::vector<uint16_t> depth(w * h);
    std::vector<uint8_t> confidence(w * h, 255);
    VoxelHashTSDF map;
    for (int n = 0; n < 24; ++n) {
        const float c[3] = {(n - 12) * .05f, 0, 0};
        for (int v = 0; v < h; ++v) for (int u = 0; u < w; ++u)
            depth[v * w + u] = c[0] + (u - k[2]) / k[0] * 2 < 0 ? 2000 : 4000;
        const auto st = map.integrate(depth.data(), w, h, k, r, c, nullptr, 0, 0, 2, confidence.data());
        assert(st.status == 0);
    }
    std::vector<float> pts;
    map.surface(pts, 100000);
    int panel = 0, wall = 0;
    for (size_t i = 2; i < pts.size(); i += 6) {
        if (std::abs(pts[i] - 2) < .01f) ++panel;
        else if (std::abs(pts[i] - 4) < .01f) ++wall;
        else assert(false && "unsupported surface at occlusion");
    }
    assert(panel > 1500 && wall > 5000);
}

// A plane at 8 * voxel * 8 lies exactly between blocks. Check every
// positive-neighbour stride, at both positive and negative world positions.
static void boundaryTest() {
    const float rotations[][9] = {
        {0,0,1, 0,1,0, -1,0,0}, {1,0,0, 0,0,1, 0,-1,0}, {1,0,0, 0,1,0, 0,0,1}
    };
    const float k[4] = {80,80,40,30};
    std::vector<uint16_t> depth(80 * 60, 1920);
    for (int axis = 0; axis < 3; ++axis) for (float origin : {0.f, -3.84f}) {
        VoxelHashTSDF map;
        float c[3] = {};
        c[axis] = origin;
        for (int i = 0; i < 3; ++i)
            map.integrate(depth.data(),80,60,k,rotations[axis],c,nullptr,0,0,2);
        std::vector<float> points;
        assert(map.surface(points,10000) > 500);
        for (size_t i = axis; i < points.size(); i += 6)
            assert(std::abs(points[i] - (origin + 1.92f)) < .001f);
    }
}

int main() {
    silhouetteTest();
    boundaryTest();
    const int w=80,h=60;
    float k[4]={80,80,40,30},r[9]={1,0,0,0,1,0,0,0,1},c[3]={0,0,0};
    std::vector<uint16_t> depth(w*h,2000);std::vector<uint8_t> weights(w*h,64);
    VoxelHashTSDF map;std::vector<float> points;
    for(int i=0;i<12;++i) map.integrate(depth.data(),w,h,k,r,c,nullptr,0,0,2,weights.data());
    assert(map.surface(points,300000)==0);
    std::fill(weights.begin(),weights.end(),255);
    for(int i=0;i<4;++i)map.integrate(depth.data(),w,h,k,r,c,nullptr,0,0,2,weights.data());
    assert(map.surface(points,300000)>100);
    for(size_t i=2;i<points.size();i+=6)assert(std::abs(points[i]-2)<.04);
    for(float x:{-5.f,5.f}) { c[0]=x;for(int i=0;i<4;++i)map.integrate(depth.data(),w,h,k,r,c,nullptr,0,0,2,weights.data()); }
    const auto dense=map.surface(points,300000);assert(dense>300);
    assert(map.surface(points,100)<=100);
    bool left=false,centre=false,right=false;
    for(size_t i=0;i<points.size();i+=6) {left|=points[i]<-3;centre|=std::abs(points[i])<2;right|=points[i]>3;}
    assert(left&&centre&&right);
    assert(map.surface(points,1)==1);assert(map.surface(points,0)==0);
    // Rejected geometry cannot hang stride loops or allocate a corrupt volume.
    const auto before=map.blocks();
    assert(map.integrate(depth.data(),w,h,k,r,c,nullptr,0,0,0).status==2);
    float badK[4]={NAN,80,40,30};
    assert(map.integrate(depth.data(),w,h,badK,r,c,nullptr,0,0,1).status==2);
    assert(map.blocks()==before);
    VoxelHashTSDF bounded(.03f,4,16,2,6,1);
    assert(bounded.integrate(depth.data(),w,h,k,r,c,nullptr,0,0,1).status==1);
    assert(bounded.blocks()==0); // capacity rejection is atomic
    std::cout<<"TSDF quality and coverage tests passed\n";
}
