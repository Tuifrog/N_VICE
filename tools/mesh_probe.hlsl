// Original synthetic test shader. No external assets or shader dumps.
#ifndef VARIANT
#define VARIANT 1
#endif
#ifndef WORK
#define WORK 32
#endif
struct Vertex { float4 position : SV_Position; float4 color : COLOR0; };
[outputtopology("triangle")]
[numthreads(32,1,1)]
void mesh_main(uint tid : SV_GroupIndex, out vertices Vertex v[3], out indices uint3 idx[1]) {
    SetMeshOutputCounts(3,1);
    if (tid < 3) {
        float t = float(tid + VARIANT) * 0.013;
        [unroll] for (uint j=0; j<WORK; ++j) {
            t = sin(t * (1.01 + float(j) * 0.0003) + float(VARIANT) * 0.0007);
        }
        float2 pos = tid == 0 ? float2(-0.5,-0.5) : (tid == 1 ? float2(0.5,-0.5) : float2(0,0.5));
        v[tid].position = float4(pos,0,1);
        v[tid].color = float4(t,t*t,abs(t),1);
    }
    if (tid == 0) idx[0] = uint3(0,1,2);
}
float4 pixel_main(Vertex v) : SV_Target0 { return v.color; }
