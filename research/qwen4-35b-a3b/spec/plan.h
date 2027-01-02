// Shared by promote.h (CPU) and promote.cuh (GPU).
static constexpr int Victims=8;
struct Promotion { int victim[Victims]; float floor[Victims]; float heat[256]; };
struct Promoted { int count, id[8], victim[8]; };
