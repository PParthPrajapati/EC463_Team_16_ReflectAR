#include "ClothGarment.h"
#include "GarmentFit.h"
#include "Async/Async.h"

namespace ReflectAR
{
	static constexpr int MaxVerts = 9000;

	// ---------------------------------------------------------------- bones
	/** Frame with Y along axisY and Z toward refZ (Unity: TRS(origin, LookRotation(z, y))). */
	static FFrame Frame(const V3& Origin, const V3& AxisY, const V3& RefZ)
	{
		const V3 y = Normalized(AxisY);
		V3 z = ProjectOnPlane(RefZ, y);
		if (z.SizeSquared() < 1e-6f) z = ProjectOnPlane(VFwd, y);
		return FFrame::Look(Origin, Normalized(z), y);
	}

	static void RestFramesOf(const FRestSkeleton& s, FFrame Out[6])
	{
		const V3 dl = FRestSkeleton::ArmDir(-1), dr = FRestSkeleton::ArmDir(1);
		const FFrame UpL = Frame(s.lSh, dl, VFwd), UpR = Frame(s.rSh, dr, VFwd);
		Out[0] = Frame(s.hipC, VUp, VFwd);
		Out[1] = Frame(s.shC, VUp, VFwd);
		Out[2] = UpL; Out[3] = UpR;
		Out[4] = Frame(s.lEl, dl, UpL.z);
		Out[5] = Frame(s.rEl, dr, UpR.z);
	}

	// ---------------------------------------------------------------- (re)build
	// Generating a garment takes 100-250 ms, so the mesh and its constraints are built on a worker
	// thread; only the swap happens on the game thread.

	bool FClothGarment::Drifted() const
	{
		auto D = [](float a, float b) { return FMath::Abs(a - b) / FMath::Max(b, 1e-3f); };
		if (D(Body.ShoulderW, Built.sw) > 0.25f || D(Body.TorsoLen, Built.L) > 0.25f
			|| D(Body.UpperL, Built.upperL) > 0.3f || D(Body.UpperR, Built.upperR) > 0.3f
			|| D(Body.ForeL, Built.foreL) > 0.3f || D(Body.ForeR, Built.foreR) > 0.3f) return true;
		// Widths in metres, as the cut uses them. Not the profiles themselves: those are measured widths
		// over a body model scaled by joint lengths, and move whenever an arm goes up. The depth profile
		// only shapes the torso while there is no mould of it.
		const float U = Body.Unit();
		for (int i = 0; i < 6; i++)
		{
			float a0, d0, a1, d1;
			FRestSkeleton::BodyModel(FBodyShape::Levels[i], Body.HipW, Body.ShoulderW, U, a0, d0);
			FRestSkeleton::BodyModel(FBodyShape::Levels[i], Built.hipW, Built.sw, Built.u, a1, d1);
			if (FMath::Abs(a0 * Body.Profile[i] - a1 * Built.Profile[i]) > 0.015f) return true;
			if (!Body.Mould.bValid && FMath::Abs(Body.DepthProfile[i] - Built.DepthProfile[i]) > 0.1f) return true;
		}
		// the mould of the torso's front and the shoulders' slope: by more than a centimetre or so
		const FBodyMould& M = Body.Mould; const FBodyMould& W = Built.Mould;
		if (M.bValid != W.bValid || M.bShoulders != W.bShoulders) return true;
		for (int r = 0; M.bValid && r < FBodyMould::Rows; r++)
			for (int c = 0; c < FBodyMould::Cols; c++)
				if (FMath::Abs(M.Front[r][c] - W.Front[r][c]) > 0.012f) return true;
		for (int i = 0; M.bShoulders && i < FBodyMould::ShN; i++)
			if (FMath::Abs(M.Sh[i] - W.Sh[i]) > 0.012f) return true;
		return false;
	}

	void FClothGarment::Prepare(double Now)
	{
		if (!Body.Valid || Pending.IsValid()) return;
		bool bRebuild = !bHasMesh;
		if (bHasMesh)
		{
			// only a sustained change is worth a rebuild (it resets the cloth); tracking jitter is not
			// (nor what is measured while they stand half out of the picture or have only just come back)
			const bool bDrift = Body.MeasuredFor > 1.f && Drifted();
			if (!bDrift) DriftSince = -1;
			else if (DriftSince < 0) DriftSince = Now;
			const double Cooldown = Now - FirstApplied < 15 ? 3 : 10;     // the measured profile settles first
			bRebuild = bDrift && Now - DriftSince > 1.5 && Now - LastApplied > Cooldown;
			// The first cut is on average shoulders, and its collar stood open round the neck like a bowl:
			// the user's own are measured half a second later, and that is no drift to be waited out.
			if (Body.Mould.bShoulders && !Built.Mould.bShoulders) bRebuild = true;
		}
		if (!bRebuild) return;
		const FRestSkeleton Skel = FRestSkeleton::From(Body);
		const FGarmentSpec* S = &Spec;
		// made from its authored mesh if the project has it, else generated from the cut
		TSharedPtr<const FGarmentAsset> Asset = Spec.Asset.IsEmpty() ? nullptr : FindGarmentAsset(Spec.Asset);
		Pending = Async(EAsyncExecution::ThreadPool, [Skel, S, Asset]() { return Generate(Skel, S, Asset); });
	}

	TSharedPtr<FClothGarment::FBuilt> FClothGarment::Generate(FRestSkeleton Skel, const FGarmentSpec* SpecPtr, TSharedPtr<const FGarmentAsset> Asset)
	{
		const FGarmentSpec& S = *SpecPtr;
		const double T0 = FPlatformTime::Seconds();
		// detail relative to the body, capped: solver cost grows with the vertex count
		const float Cell = GarmentMesher::DefaultCell * FMath::Max(Skel.u, 0.8f);
		TSharedPtr<FGarmentMeshData> D;
		if (Asset.IsValid()) D = FitGarmentAsset(*Asset, Skel, S.AssetEase, S.Iron);
		else
		{
			D = GarmentMesher::Build(Skel, S, Cell);
			if (D->Rest.Num() > MaxVerts)
				D = GarmentMesher::Build(Skel, S, Cell * FMath::Sqrt(D->Rest.Num() / (MaxVerts * 0.9f)));
		}
		// an authored mesh comes draped on a mannequin, but smoothly: without a little extra fabric it
		// fits the user like a moulded shell, with no folds at the elbows or down the body
		const float Slack = Asset.IsValid() ? FMath::Max(S.Slack, 0.03f) : S.Slack;
		TSharedPtr<FBuilt> R = MakeShared<FBuilt>();
		R->Skel = Skel; R->Data = D; R->bAuthored = Asset.IsValid();
		const int N = D->Rest.Num();
		R->MaxDist.SetNum(N); R->SkinK.SetNum(N);
		// Only the yoke, collar and sleeve caps are sewn to the body's motion. Below them the cloth is
		// free: it hangs from there and rests on the body. The leash is just a safety limit, and
		// elastic bands (ribbed hem, cuffs) hold on to the body.
		const float Leash = FMath::Min((0.07f + 2.f * S.Ease) * S.Drape, 0.2f) * Skel.u;
		for (int i = 0; i < N; i++)
		{
			const float l = D->Looseness[i], Band = D->Band[i];
			// Around the armholes and across the upper chest the cloth is cut close and many seams
			// meet: there it keeps to its cut within a couple of centimetres, or it slips into the
			// armpit and under the arm. It hangs free from the chest down and along the sleeves.
			const float High = Ramp(0.5f, 0.8f, D->Rest[i].Y / Skel.L);
			R->MaxDist[i] = Lerp(Lerp(0.002f, Leash * Lerp(1.f, 0.15f, High), Ramp(0.02f, 0.18f, l)), 0.012f * Skel.u, Band);
			R->SkinK[i] = FMath::Max3(Lerp(0.5f, 0.f, Ramp(0.f, 0.1f, l)), 0.2f * Band, 0.15f * High);
		}
		const TArray<int32>& Tris = D->Tris;
		TMap<int64, int32> EdgeSet;                                 // edge -> first opposite vertex
		TMap<int64, int32> EdgeIdx;                                 // edge -> its index in EA / EB
		TArray<uint8> Shared;                                       // per edge: used by two triangles
		auto Key = [](int32 a, int32 b) { return a < b ? (int64(a) << 32) | uint32(b) : (int64(b) << 32) | uint32(a); };
		for (int t = 0; t < Tris.Num(); t += 3)
			for (int e = 0; e < 3; e++)
			{
				const int a = Tris[t + e], b = Tris[t + (e + 1) % 3], Opp = Tris[t + (e + 2) % 3];
				const int64 K = Key(a, b);
				if (const int32* O = EdgeSet.Find(K)) { if (*O != Opp) { R->BA.Add(*O); R->BB.Add(Opp); } Shared[EdgeIdx[K]] = 1; }   // bending across the shared edge
				else { EdgeSet.Add(K, Opp); EdgeIdx.Add(K, R->EA.Num()); R->EA.Add(a); R->EB.Add(b); Shared.Add(0); }
			}
		R->ERest.SetNum(R->EA.Num()); R->BRest.SetNum(R->BA.Num());
		// Slack: the free fabric is a little larger than the shape it is held on, as a sewn garment
		// is, so it can't lie smooth and gathers into folds between the yoke, the bands and the body.
		auto Free = [&D](int a, int b)
		{
			// (sleeves stack into folds along the arm; the same extra on the body only reads as bagginess)
			float ArmW = 0.f;
			for (int k = 0; k < 4; k++) { if (D->Weights[a].Bone[k] >= 2) ArmW += 0.5f * D->Weights[a].W[k]; if (D->Weights[b].Bone[k] >= 2) ArmW += 0.5f * D->Weights[b].W[k]; }
			return Ramp(0.05f, 0.3f, FMath::Min(D->Looseness[a], D->Looseness[b])) * (1.f - FMath::Max(D->Band[a], D->Band[b])) * FMath::Lerp(0.4f, 1.f, Clamp01(ArmW));
		};
		for (int i = 0; i < R->EA.Num(); i++)
			R->ERest[i] = V3::Distance(D->Rest[R->EA[i]], D->Rest[R->EB[i]]) * (1.f + Slack * Free(R->EA[i], R->EB[i]));
		for (int i = 0; i < R->BA.Num(); i++)
			R->BRest[i] = V3::Distance(D->Rest[R->BA[i]], D->Rest[R->BB[i]]) * (1.f + Slack * Free(R->BA[i], R->BB[i]));
		// The solver applies the bending constraints one after another, each reading and writing only
		// its own two vertices, so two constraints with no vertex in common give the same result in
		// either order. Put them in dependency levels (a constraint's level is one more than the highest
		// level so far of either of its vertices) and sort by level, keeping the order within a level:
		// two constraints that share a vertex are always in different levels, the earlier one lower, so
		// they stay in their order and the cloth comes out bit for bit the same. Neighbouring
		// constraints in the sorted list then seldom touch the same vertex, so the processor no longer
		// has to wait for one to finish before it starts the next.
		{
			const int M = R->BA.Num();
			TArray<int32> Level, LastLevel, Start;
			Level.SetNumUninitialized(M); LastLevel.Init(0, N);
			int32 MaxLevel = 0;
			for (int k = 0; k < M; k++)
			{
				const int32 L = FMath::Max(LastLevel[R->BA[k]], LastLevel[R->BB[k]]) + 1;
				Level[k] = L; LastLevel[R->BA[k]] = LastLevel[R->BB[k]] = L;
				MaxLevel = FMath::Max(MaxLevel, L);
			}
			Start.Init(0, MaxLevel + 2);                              // counting sort: stable
			for (int k = 0; k < M; k++) Start[Level[k] + 1]++;
			for (int l = 1; l < Start.Num(); l++) Start[l] += Start[l - 1];
			TArray<int32> SA, SB; TArray<float> SRest;
			SA.SetNumUninitialized(M); SB.SetNumUninitialized(M); SRest.SetNumUninitialized(M);
			for (int k = 0; k < M; k++)
			{
				const int32 To = Start[Level[k]]++;
				SA[To] = R->BA[k]; SB[To] = R->BB[k]; SRest[To] = R->BRest[k];
			}
			R->BA = MoveTemp(SA); R->BB = MoveTemp(SB); R->BRest = MoveTemp(SRest);
		}
		// for shading: neighbours per vertex, and distance along the cloth from the nearest edge
		// of the garment (an edge used by one triangle), relaxed over the mesh edges
		float SumE = 0.f;
		for (float e : R->ERest) SumE += e;
		R->MeanEdge = R->EA.Num() > 0 ? SumE / R->EA.Num() : 0.02f;
		R->InvDeg.Init(0.f, N); R->EdgeDist.Init(EdgeBand, N);
		for (int i = 0; i < R->EA.Num(); i++)
		{
			R->InvDeg[R->EA[i]] += 1.f; R->InvDeg[R->EB[i]] += 1.f;
			if (!Shared[i]) R->EdgeDist[R->EA[i]] = R->EdgeDist[R->EB[i]] = 0.f;
		}
		for (float& d : R->InvDeg) d = d > 0.f ? 1.f / d : 0.f;
		for (int Pass = 0; Pass < 8; Pass++)
			for (int i = 0; i < R->EA.Num(); i++)
			{
				float& da = R->EdgeDist[R->EA[i]]; float& db = R->EdgeDist[R->EB[i]];
				da = FMath::Min(da, db + R->ERest[i]);
				db = FMath::Min(db, da + R->ERest[i]);
			}
		for (float& d : R->EdgeDist) d = Clamp01(d / EdgeBand);
		R->Ms = float((FPlatformTime::Seconds() - T0) * 1000.0);
		return R;
	}

	void FClothGarment::ApplyPending(double Now)
	{
		if (!Pending.IsValid() || !Pending.IsReady()) return;
		TSharedPtr<FBuilt> R = Pending.Get();
		Pending.Reset();
		if (!R.IsValid() || !R->Data.IsValid() || R->Data->Rest.Num() == 0) return;
		// The same authored mesh cut to a slightly different build: vertex i is still vertex i, so the
		// cloth goes on from where it hangs and is eased to the new cut (Step), not dropped into place anew.
		const bool bSame = bHasMesh && bSimInit && bAuthored && R->bAuthored && R->Data->Rest.Num() == X.Num()
			&& R->EA.Num() == EA.Num() && R->BA.Num() == BA.Num() && Now - LastStep < 0.25;
		const float SwOld = Built.sw;
		Built = R->Skel; Data = R->Data; bAuthored = R->bAuthored;
		MaxDist = MoveTemp(R->MaxDist); SkinK = MoveTemp(R->SkinK);
		EA = MoveTemp(R->EA); EB = MoveTemp(R->EB); BA = MoveTemp(R->BA); BB = MoveTemp(R->BB);
		ERestTo = MoveTemp(R->ERest); BRestTo = MoveTemp(R->BRest);
		if (bSame) { ERestFrom = ERest; BRestFrom = BRest; } else { ERest = ERestTo; BRest = BRestTo; }
		EdgeDist = MoveTemp(R->EdgeDist); InvDeg = MoveTemp(R->InvDeg); MeanEdge = R->MeanEdge;
		const int N = Data->Rest.Num();
		X.SetNum(N); Prev.SetNum(N); Target.SetNum(N); LastTarget.SetNum(N); SimN.SetNum(N);
		Lap.SetNum(N);
		if (!bSame) Ao.Init(1.f, N);
		// how much of each vertex is sleeve, and on which part of which arm
		ArmW.Init(0.f, N); ArmBone.Init(2, N);
		for (int i = 0; i < N; i++)
		{
			const FBoneWeights& Bw = Data->Weights[i];
			float Best = 0.f;
			for (int k = 0; k < 4; k++)
				if (Bw.Bone[k] >= 2) { ArmW[i] += Bw.W[k]; if (Bw.W[k] > Best) { Best = Bw.W[k]; ArmBone[i] = uint8(Bw.Bone[k]); } }
		}

		const int Rn = Data->RenderToSim.Num();
		BodySection = FMeshSection();
		BodySection.Pos.SetNum(Rn); BodySection.Nrm.SetNum(Rn); BodySection.Tan.SetNum(Rn);
		BodySection.Col.Init(FColor::White, Rn);
		BodySection.UV = Data->UV;
		BodySection.Tris = Data->RenderTris;
		for (int i = 0; i < Rn; i++)
		{
			BodySection.Pos[i] = Data->Rest[Data->RenderToSim[i]];
			BodySection.Nrm[i] = Data->RestN[Data->RenderToSim[i]];
			BodySection.Tan[i] = V4(1, 0, 0, 1);
		}
		Trims = FGarmentTrims::Build(*Data, Built, Spec);
		const int Bn = Data->RibVerts.Num();
		RibSection = FMeshSection();
		RibSection.Pos.SetNumZeroed(Bn); RibSection.Nrm.SetNumZeroed(Bn); RibSection.Tan.Init(V4(1, 0, 0, 1), Bn);
		RibSection.UV = Data->RibUV;
		RibSection.Tris = Data->RibTris;
		RestFramesOf(Built, RestFrames);
		DownArm.Reset();
		for (int k = 0; k < EA.Num(); k++)
		{
			int32 a = EA[k], b = EB[k];
			if (FMath::Min(ArmW[a], ArmW[b]) < 0.9f || (ArmBone[a] & 1) != (ArmBone[b] & 1)) continue;
			auto Fore = [&](int32 i) { const FBoneWeights& W = Data->Weights[i]; float f = 0.f; for (int j = 0; j < 4; j++) if (W.Bone[j] >= 4) f += W.W[j]; return f; };
			const uint8 Side = ArmBone[a] & 1;
			const float f = 0.5f * (Fore(a) + Fore(b));
			const V3 E = Data->Rest[a] - Data->Rest[b];
			const float Al = Dot(E, Normalized(LerpU(RestFrames[2 + Side].y, RestFrames[4 + Side].y, f)));
			if (Al * Al < 0.4f * E.SizeSquared()) continue;
			if (Al < 0.f) Swap(a, b);
			DownArm.Add({ a, b, FMath::Abs(Al), f, Side });
		}
		FTorsoRows Worn = Torso;
		for (float& a : Worn.A) a *= Built.sw / SwOld;            // (Step scales the rows by the shoulders' width over the cut's)
		// the body's cross-section vs height (rest units), closing in a dome under the shoulder line
		float MinY = Spec.Hem * Built.L;
		for (const V3& p : Data->Rest) MinY = FMath::Min(MinY, p.Y);
		Torso.T0 = MinY / Built.L - 0.2f; Torso.T1 = 1.06f;
		for (int k = 0; k < TorsoRows; k++)
		{
			const float t = FMath::Lerp(Torso.T0, Torso.T1, k / float(TorsoRows - 1));
			// (starting well below it: the garment's own shoulders round off there, and are sewn on)
			const float Cap = Clamp01((t - 0.66f) / (Torso.T1 - 0.1f - 0.66f)), Dome = FMath::Sqrt(FMath::Max(1.f - Cap * Cap, 0.f));
			for (int c = 0; c < FBodyMould::Cols; c++)
			{
				Built.TorsoSection(t * Built.L, c * FBodyMould::ColStep, Torso.A[k], Torso.C[k], Torso.F[k][c], Torso.B[k]);
				Torso.F[k][c] *= Dome;
			}
			Torso.A[k] *= FMath::Lerp(1.f, Dome, 0.5f); Torso.B[k] *= Dome; Torso.C[k] *= Dome;
		}
		TorsoFrom = Worn; TorsoTo = Torso;
		TSharedPtr<FLetMesh> Lm = MakeShared<FLetMesh>();
		Lm->Tris = Data->Tris; Lm->EA = EA; Lm->EB = EB; Lm->InvDeg = InvDeg;
		Lm->Give.SetNumUninitialized(N);
		// (a collar stays on the neck: there is nothing of the user's shirt to cover up there)
		for (int i = 0; i < N; i++) Lm->Give[i] = 1.f - 0.65f * Ramp(Built.L + 0.05f * Built.u, Built.L + 0.09f * Built.u, Data->Rest[i].Y) * (1.f - Ramp(0.05f * Built.u, 0.075f * Built.u, FMath::Abs(Data->Rest[i].X)));
		Lm->Torso.SetNumUninitialized(N);
		for (int i = 0; i < N; i++) Lm->Torso[i] = 1.f - Clamp01(ArmW[i]);
		LetMesh = Lm;
		bHasMesh = true;
		bSimInit = bSame;
		if (bSame) RefitAge = 0.f; else RefitAge = RefitTime;
		Carry.Reset();
		bTopologyChanged = true;
		LastApplied = Now;
		if (RebuildCount == 0) FirstApplied = Now;
		DriftSince = -1;
		LastBuildMs = R->Ms;
		RebuildCount++;
	}

	void FClothGarment::SkinTargets()
	{
		const V3* J = Body.J;
		const V3 dUL = J[LM::LElbow] - J[LM::LShoulder], dUR = J[LM::RElbow] - J[LM::RShoulder];
		// Each arm bone is its parent's frame swung the shortest way onto the bone's direction: no
		// twist about the arm. Built against a fixed "forward" instead, the frame spun about the arm
		// whenever the arm pointed towards or away from the camera, and a sleeve skinned between two
		// bones a half turn apart was wrung into a ribbon.
		const FFrame Chest = Body.ChestFrame();
		const FFrame& RC = RestFrames[1];
		auto Carried = [&](const FFrame& Rest)               // a rest frame's axes, turned with the chest
		{
			FFrame f;
			auto T = [&](const V3& v) { return Chest.x * Dot(v, RC.x) + Chest.y * Dot(v, RC.y) + Chest.z * Dot(v, RC.z); };
			f.x = T(Rest.x); f.y = T(Rest.y); f.z = T(Rest.z);
			return f;
		};
		auto Swung = [](const FFrame& Ref, const V3& Origin, const V3& Along, const V3& FwdHint)
		{
			const float Len = Along.Size();
			const V3 b = Len > 1e-4f ? Along / Len : Ref.y;
			const float c = Dot(Ref.y, b);
			if (c < -0.9f) return Frame(Origin, b, FwdHint);   // folded right back: any twist is as good
			const V3 Ax = Cross(Ref.y, b);
			auto R = [&](const V3& v) { return v * c + Cross(Ax, v) + Ax * (Dot(Ax, v) / (1.f + c)); };
			FFrame f;
			f.o = Origin; f.y = b; f.z = Normalized(ProjectOnPlane(R(Ref.z), b)); f.x = Cross(f.y, f.z);
			return f;
		};
		const FFrame UpL = Swung(Carried(RestFrames[2]), J[LM::LShoulder], dUL, Body.Fwd);
		const FFrame UpR = Swung(Carried(RestFrames[3]), J[LM::RShoulder], dUR, Body.Fwd);
		const FFrame Cur[6] =
		{
			Body.PelvisFrame(), Chest, UpL, UpR,
			Swung(UpL, J[LM::LElbow], J[LM::LWrist] - J[LM::LElbow], UpL.z),
			Swung(UpR, J[LM::RElbow], J[LM::RWrist] - J[LM::RElbow], UpR.z),
		};
		for (int b = 0; b < 6; b++) { SkinM[b] = FAffine::Between(RestFrames[b], Cur[b]); BoneAxis[b] = Cur[b].y; BoneOrigin[b] = Cur[b].o; }
		const TArray<FBoneWeights>& W = Data->Weights; const TArray<V3>& R = Data->Rest;
		for (int i = 0; i < R.Num(); i++)
		{
			const FBoneWeights& Bw = W[i];
			Target[i] = SkinM[Bw.Bone[0]].Apply(R[i]) * Bw.W[0] + SkinM[Bw.Bone[1]].Apply(R[i]) * Bw.W[1]
				+ SkinM[Bw.Bone[2]].Apply(R[i]) * Bw.W[2] + SkinM[Bw.Bone[3]].Apply(R[i]) * Bw.W[3];
			// a collar is cut straight above the shoulders, but a neck leans forward: it goes with the
			// neck, or seen from the side its back stands off the nape by a hand's width. (Its front a little less
			// so: that is wide of the throat to begin with.)
			// The yoke round it stays on the shoulders: led along, it rode up beside the neck.
			if (R[i].Y > Built.L + 0.04f * Built.u)
				Target[i] += NeckLean * (Ramp(0.04f, 0.1f, (R[i].Y - Built.L) / Built.u) * (1.f - Ramp(0.07f, 0.11f, FMath::Sqrt(R[i].X * R[i].X + R[i].Z * R[i].Z) / Built.u)) * Lerp(1.f, 0.75f, Ramp(-0.02f, 0.05f, R[i].Z / Built.u)));
		}
	}

	/** Capsules approximating the actual body (no ease), for cloth collisions. */
	void FClothGarment::BuildColliders()
	{
		Colliders.Reset();
		const float u = Body.Unit();
		for (int k = 0; k < 5; k++)
		{
			const float y = FMath::Lerp(Spec.Hem - 0.1f, 0.92f, k / 4.f) * Body.TorsoLen;
			float a, d;
			Built.TorsoRadii(y, a, d);
			a *= Body.ShoulderW / Built.sw; d *= 0.95f;
			const float w = SmoothStep(0.f, 1.f, (y / Body.TorsoLen - 0.1f) / 0.7f);
			const V3 r = SlerpDir(Body.PRight, Body.Right, w);
			const V3 c = Body.HipC + Body.Up * y;
			const float Half = FMath::Max(a - d, 0.005f);
			Colliders.Emplace(c - r * Half, c + r * Half, d);
		}
		const V3* J = Body.J;
		Colliders.Emplace(J[LM::LShoulder], J[LM::RShoulder], (bAuthored ? 0.04f : 0.05f) * u);   // under the authored garments' sloped shoulders
		Colliders.Emplace(J[LM::LShoulder], J[LM::LElbow], UpperArmR * u);
		Colliders.Emplace(J[LM::RShoulder], J[LM::RElbow], UpperArmR * u);
		Colliders.Emplace(J[LM::LElbow], J[LM::LWrist], ForearmR * u);
		Colliders.Emplace(J[LM::RElbow], J[LM::RWrist], ForearmR * u);
		// neck, clear of the yoke, for the height of a collar and leaning as the collar does: led to
		// the head itself it pressed into one side of the collar and crumpled the band there.
		Colliders.Emplace(Body.ShC + Body.Up * 0.05f * u + NeckLean * 0.2f, Body.ShC + Body.Up * 0.19f * u + NeckLean, 0.05f * u);
	}

	void FClothGarment::Outline(TArray<FCapsuleB>& Into) const
	{
		const float R = Room();
		for (int i = 0; i < 6 && i < Colliders.Num(); i++)      // 5 torso levels + the shoulder line
			Into.Emplace(Colliders[i].a, Colliders[i].b, Colliders[i].r + R);
	}

	// ---------------------------------------------------------------- simulation
	/** Pushes P out of the torso: an ellipse per height that twists from the pelvis to the chest. */
	bool FClothGarment::CollideTorso(V3& P, V3& OutN) const
	{
		const V3 Rel = P - Body.HipC;
		const float y = Dot(Rel, Body.Up);
		float f = (y / Body.TorsoLen - Torso.T0) / (Torso.T1 - Torso.T0) * (TorsoRows - 1);
		if (f < 0.f || f >= TorsoRows - 1) return false;
		const int k = int(f); f -= k;
		const float a = FMath::Lerp(Torso.A[k], Torso.A[k + 1], f) * TorsoScale + Thick;
		const V3 R = LerpU(TorsoR[k], TorsoR[k + 1], f), F = Cross(R, Body.Up);
		const float x = Dot(Rel, R), z = Dot(Rel, F) - FMath::Lerp(Torso.C[k], Torso.C[k + 1], f);
		// behind the section's centre the generic back; in front of it the measured surface there
		float d = FMath::Lerp(Torso.B[k], Torso.B[k + 1], f);
		if (z > 0.f)
		{
			const float fc = FMath::Abs(x) / (a * FBodyMould::ColStep);
			d = FMath::Lerp(FBodyMould::AcrossAt(Torso.F[k], fc), FBodyMould::AcrossAt(Torso.F[k + 1], fc), f);
		}
		d += Thick;
		if (d < 0.012f) return false;
		const float q2 = x * x / (a * a) + z * z / (d * d);
		if (q2 >= 1.f) return false;
		// one Newton step of q - 1 = 0 along its gradient (radial near the axis, where that vanishes)
		const float q = FMath::Sqrt(q2);
		float gx = x / (a * a), gz = z / (d * d);
		if (q < 0.25f) { gx = x + 1e-4f; gz = z + 1e-4f; }
		const float gl = FMath::Sqrt(gx * gx + gz * gz);
		OutN = (R * gx + F * gz) / gl;
		const float Push = q < 0.25f ? FMath::Min(a, d) * (1.f - q) : (1.f - q) * q / gl;
		P += OutN * FMath::Min(Push, 0.05f);
		return true;
	}

	/**
	 * After a refit, the targets start where the old cut had them and move over to the new one in
	 * RefitTime: the difference is kept in the body's axes, so it turns with the user meanwhile.
	 */
	void FClothGarment::EaseRefit(float Dt)
	{
		if (RefitAge >= RefitTime) return;
		const int N = Target.Num();
		const V3 R = Body.Right, U = Body.Up, F = Body.Fwd;
		if (Carry.Num() != N)
		{
			Carry.SetNumUninitialized(N, EAllowShrinking::No);
			for (int i = 0; i < N; i++)
			{
				const V3 D = LastTarget[i] - Target[i];
				Carry[i] = V3(Dot(D, R), Dot(D, U), Dot(D, F));
			}
		}
		else RefitAge += Dt;
		const float K = 1.f - Ramp(0.f, RefitTime, RefitAge);
		for (int i = 0; i < N; i++) Target[i] += (R * Carry[i].X + U * Carry[i].Y + F * Carry[i].Z) * K;
		Torso = FTorsoRows::Blend(TorsoTo, TorsoFrom, K);         // what it lies on moves over with it,
		for (int k = 0; k < ERest.Num(); k++) ERest[k] = FMath::Lerp(ERestTo[k], ERestFrom[k], K);     // and its size
		for (int k = 0; k < BRest.Num(); k++) BRest[k] = FMath::Lerp(BRestTo[k], BRestFrom[k], K);
	}

	void FClothGarment::Step(float Dt, double Now)
	{
		if (!Body.Valid) return;
		ApplyPending(Now);
		Prepare(Now);
		if (!bHasMesh) return;
		const double T0 = FPlatformTime::Seconds();
		// (0.4: a collar's rim is two fifths of the way from the shoulder joints up to the ears)
		const V3 Lean = ProjectOnPlane(Body.HeadC - Body.ShC, Body.Up) * 0.4f;
		NeckLean = LerpV(NeckLean, Lean * FMath::Min(1.f, 0.06f * Body.Unit() / FMath::Max(Lean.Size(), 1e-4f)), bSimInit ? 1.f - FMath::Exp(-Dt / 0.2f) : 1.f);
		SkinTargets();
		EaseRefit(Dt);
		BuildColliders();
		const int N = X.Num();
		const bool bFresh = !bSimInit;
		if (!bSimInit) { X = Target; Prev = Target; LastTarget = Target; bSimInit = true; for (int b = 0; b < 6; b++) LastM[b] = SkinM[b]; }
		// worn again after a while off: it comes back as it last hung, carried to the current pose
		const bool bResume = bCarried || Now - LastStep > 0.25;
		bCarried = false;
		LastStep = Now;
		// Carry the cloth along with the body's own motion, its folds turned with the bone they hang on.
		// (Only shifted, a fold that stood out behind an arm was in the arm's way once that had swung
		// round, and a sleeve crumpled into a ball about it.)
		FAffine Turn[6];
		for (int b = 0; b < 6; b++)
		{
			const FAffine &A = SkinM[b], &O = LastM[b];
			Turn[b].c0 = A.c0 * O.c0.X + A.c1 * O.c1.X + A.c2 * O.c2.X;
			Turn[b].c1 = A.c0 * O.c0.Y + A.c1 * O.c1.Y + A.c2 * O.c2.Y;
			Turn[b].c2 = A.c0 * O.c0.Z + A.c1 * O.c1.Z + A.c2 * O.c2.Z;
			LastM[b] = A;
		}
		// Nobody turns by more than some 18 degrees from one picture to the next (500 a second). Seen from
		// behind, a turn is sometimes only noticed late and then all at once, by 60: that is a correction,
		// not a movement, and the part of it left to inertia wrung the whole garment for half a second.
		auto Angle = [](const FAffine& A) { return FMath::Acos(FMath::Clamp((A.c0.X + A.c1.Y + A.c2.Z - 1.f) * 0.5f, -1.f, 1.f)); };
		const float TurnCap = FMath::DegreesToRadians(18.f) / FMath::Max3(Angle(Turn[0]), Angle(Turn[1]), 1e-3f);
		// What is left to inertia is a share of every change in the body's speed, as the cloth lags behind
		// when the user sets off and swings on when they stop. The speed is evened out first: the body
		// moves in steps, with each picture of the camera, and each step a few millimetres out. The cloth
		// used to be held back by a part of those very steps, which shook all its folds, thirty times a second.
		const float Even = 1.f - FMath::Exp(-Dt / SwingTime), PerS = FMath::Min(TurnCap, 1.f) / FMath::Max(Dt, 1e-3f);
		BodyVel.SetNumZeroed(N);
		for (int i = 0; i < N; i++)
		{
			const FBoneWeights& Bw = Data->Weights[i];
			auto Turned = [&](const V3& v)
			{
				V3 o = V3::ZeroVector;
				for (int k = 0; k < 4; k++) if (Bw.W[k] > 0.f) o += Turn[Bw.Bone[k]].Apply(v) * Bw.W[k];
				return o;
			};
			const V3 Off = X[i] - LastTarget[i], Vel = X[i] - Prev[i];
			X[i] = Target[i] + Turned(Off);
			if (bFresh || bResume) { Prev[i] = X[i]; BodyVel[i] = V3::ZeroVector; }
			else
			{
				const V3 Dv = ((Target[i] - LastTarget[i]) * PerS - BodyVel[i]) * Even;
				BodyVel[i] += Dv;
				Prev[i] = X[i] - Turned(Vel) + Dv * (Swing * LastH);
			}
			LastTarget[i] = Target[i];
		}

		StartLetOut();

		TorsoScale = Body.ShoulderW / Built.sw;
		for (int k = 0; k < TorsoRows; k++)
		{
			const float t = FMath::Lerp(Torso.T0, Torso.T1, k / float(TorsoRows - 1));
			TorsoR[k] = SlerpDir(Body.PRight, Body.Right, SmoothStep(0.f, 1.f, (t - 0.1f) / 0.7f));
		}

		Dt = FMath::Min(Dt, 1.f / 30.f);
		// Frame times vary by a millisecond or two and now and then double. How much weight and
		// stretch a substep sees goes with its square, so the cloth would bob with them: the step
		// length follows the frame time slowly instead (0.5 s), and running a little ahead or behind
		// the clock for a moment doesn't show.
		SimDt = bFresh || bResume ? Dt : SimDt + (Dt - SimDt) * (1.f - FMath::Exp(-Dt / 0.5f));
		// a garment put on for the first time drops into place: settle it a little before it is shown
		const int Steps = bFresh ? Substeps * (bAuthored ? 3 : 10) : Substeps;   // an authored mesh starts out draped
		const float h = bFresh ? 1.f / 480.f : SimDt / Substeps, h2 = h * h;
		const V3 G = Fall * 9.81f * Spec.Density * h2;
		const float Keep = 1.f - Clamp01((bFresh ? 4.f : 1.f) * Spec.Damping * h * 60.f);
		const float AS = Spec.Stretch / h2, AC = Spec.Compress / h2, AB = Spec.Bend / h2;
		// X - Prev is a distance over the last substep's length: as a velocity for this one's
		if (LastH > 0.f && LastH != h) for (int i = 0; i < N; i++) Prev[i] = X[i] - (X[i] - Prev[i]) * (h / LastH);
		LastH = h;
		const int NC = Colliders.Num();
		ColCenter.SetNum(NC); ColBound.SetNum(NC);
		for (int c = 0; c < NC; c++)
		{
			ColCenter[c] = (Colliders[c].a + Colliders[c].b) * 0.5f;
			const float Rr = V3::Distance(Colliders[c].a, Colliders[c].b) * 0.5f + Colliders[c].r + Thick;
			ColBound[c] = Rr * Rr;
		}
		const float SkinRate = h * 60.f, Unit = Body.Unit();
		// how far each elbow is bent: from nothing at 25 degrees to all at 60
		const float Bend[2] = { Ramp(0.09f, 0.5f, 1.f - Dot(BoneAxis[2], BoneAxis[4])), Ramp(0.09f, 0.5f, 1.f - Dot(BoneAxis[3], BoneAxis[5])) };
		// Threads rubbing on each other: how much of the difference in speed between two neighbours goes
		// in one substep. A push (an arm drawn across the chest) otherwise ran on through the whole front
		// as waves for a second. It slows neither the garment as a whole nor a fold that is still forming
		// for long. Sleeves have less of it: they must drop back down the arm quickly.
		const float Rub[2] = { 0.5f * (1.f - FMath::Exp(-RubTorso * h)), 0.5f * (1.f - FMath::Exp(-RubSleeve * h)) };
		// how far a sewn-on vertex is pulled to the body in one substep: the same in every substep
		SkinBlend.SetNumUninitialized(N, EAllowShrinking::No);
		for (int i = 0; i < N; i++) SkinBlend[i] = SkinK[i] > 0.f ? 1.f - FMath::Pow(1.f - SkinK[i], SkinRate) : 0.f;

		// down each arm, from the upper arm's direction to the forearm's
		V3 ArmDown[2][9];
		for (int b = 0; b < 2; b++) for (int k = 0; k < 9; k++) ArmDown[b][k] = Normalized(LerpU(BoneAxis[2 + b], BoneAxis[4 + b], k / 8.f));

		// A sleeve may gather along the arm, but not turn back on itself: cloth knows nothing of the
		// cloth beside it, and at a bent elbow the fold went through the sleeve and stood open inside out.
		auto Unfold = [&]()
		{
			for (const FDownArm& E : DownArm)
			{
				const V3 Ax = ArmDown[E.Side][FMath::RoundToInt(E.Fore * 8.f)];
				const float Short = Gather * E.Along - Dot(X[E.a] - X[E.b], Ax);
				if (Short <= 0.f) continue;
				const V3 Back = Ax * (0.5f * Short);
				X[E.a] += Back; Prev[E.a] += Back; X[E.b] -= Back; Prev[E.b] -= Back;
			}
		};

		for (int s = 0; s < Steps; s++)
		{
			// predict (Verlet with damping)
			for (int i = 0; i < N; i++)
			{
				const V3 V = (X[i] - Prev[i]) * Keep;
				Prev[i] = X[i];
				X[i] += V + G;
			}
			// stretch / compression (XPBD, one iteration per small substep). Compression is much
			// softer than stretch but not free, so slack buckles into folds instead of vanishing.
			for (int k = 0; k < EA.Num(); k++)
			{
				const int a = EA[k], b = EB[k];
				const V3 D = X[a] - X[b];
				const float Len = D.Size();
				if (Len < 1e-7f) continue;
				const float C = Len - ERest[k];
				const float Dl = -C / (2.f + (C > 0 ? AS : AC));
				const V3 Corr = D * (Dl / Len);
				X[a] += Corr; X[b] -= Corr;
			}
			// bending (distance across each pair of triangles)
			for (int k = 0; k < BA.Num(); k++)
			{
				const int a = BA[k], b = BB[k];
				const V3 D = X[a] - X[b];
				const float Len = D.Size();
				if (Len < 1e-7f) continue;
				const float Dl = -(Len - BRest[k]) / (2.f + AB);
				const V3 Corr = D * (Dl / Len);
				X[a] += Corr; X[b] -= Corr;
			}
			for (int k = 0; k < EA.Num(); k++)
			{
				const int a = EA[k], b = EB[k];
				const V3 Dv = ((X[a] - Prev[a]) - (X[b] - Prev[b])) * FMath::Lerp(Rub[0], Rub[1], FMath::Max(ArmW[a], ArmW[b]));
				Prev[a] += Dv; Prev[b] -= Dv;
			}
			Unfold();
			// What pushes the cloth aside moves it, but doesn't throw it: the body steps with the camera's
			// pictures, and a push of a centimetre in one substep was taken for a speed of metres a second.
			// The cloth flew off, was caught by its neighbours, and its folds collapsed and formed anew.
			auto Rest = [this](int i, const V3& P, const V3& Nn, float Push)
			{
				const float Out = Dot(P - Prev[i], Nn);
				if (Out > 0.f) Prev[i] += Nn * FMath::Min(Out, Push);
			};
			// sewn-on regions follow the body; the rest collides with it, on a leash
			for (int i = 0; i < N; i++)
			{
				V3 P = X[i];
				const V3 T = Target[i];
				if (SkinK[i] > 0.f) P = LerpU(P, T, SkinBlend[i]);
				const float M = MaxDist[i];
				if (M > 0.02f)                                   // the yoke is sewn on: nothing to collide
				{
					V3 Nrm;
					// The front and back hang between the body and the arms. An arm the tracker moved through
					// them in one step, as in a turn, had pushed the cloth out on its far side, and a hem
					// stayed hooked over the arm until that was next raised: cloth beyond an arm's middle,
					// seen from the body, is led back past it before the arm pushes.
					for (int c = 6; ArmW[i] < 0.1f && c < 10; c++)
					{
						const FCapsuleB& Cap = Colliders[c];
						const V3 Ax = Cap.b - Cap.a, On = Cap.Closest(P);
						if ((P - On).SizeSquared() > FMath::Square(3.f * Cap.r) || (c < 8 && Dot(On - Cap.a, Ax) < 0.3f * Ax.SizeSquared())) continue;   // (at the shoulder the two are one)
						const V3 From = Body.HipC + Body.Up * FMath::Clamp(Dot(On - Body.HipC, Body.Up), 0.f, Body.TorsoLen);
						const V3 Away = ProjectOnPlane(On - From, Normalized(Ax));
						const float Al = Away.Size();
						if (Al < 0.08f * Unit) continue;             // an arm held out sideways has no far side
						const float Past = Dot(P - On, Away) / Al;
						if (Past > 0.f) { const V3 Back = Away * (FMath::Min(Past, 0.005f * Unit) / Al); P -= Back; Prev[i] -= Back; }
					}
					for (int c = FirstLimb; c < NC; c++)
					{
						if ((ColCenter[c] - P).SizeSquared() > ColBound[c]) continue;   // outside the capsule's bounding sphere
						const FCapsuleB& Cap = Colliders[c];
						Nrm = P - Cap.Closest(P);
						const float R = Cap.r + Thick, Dd = Nrm.SizeSquared();
						if (Dd < R * R && Dd > 1e-10f)
						{
							const float Dist = FMath::Sqrt(Dd);
							P += Nrm * ((R - Dist) / Dist);
							Rest(i, P, Nrm / Dist, R - Dist);
							// friction: kill some tangential motion while in contact
							const V3 Vel = P - Prev[i];
							const V3 Vn = Nrm * (Dot(Vel, Nrm) / Dd);
							Prev[i] += (Vel - Vn) * Friction;
						}
					}
					// the torso last: where an arm presses into a wide body, the cloth stays outside the body
					const V3 Before = P;
					if (CollideTorso(P, Nrm))
					{
						Rest(i, P, Nrm, Dot(P - Before, Nrm));
						const V3 Vel = P - Prev[i];
						Prev[i] += (Vel - Nrm * Dot(Vel, Nrm)) * Friction;
					}
				}
				V3 Off = P - T;
				// Fabric barely stretches, but a few solver passes over a garment's whole length leave
				// it sagging like rubber: it may not hang lower than a little below where its cut
				// puts it. In and out, and sideways, it is free up to the leash.
				const float Down = Dot(Off, Body.Up);
				if (Down < -MaxSag) Off -= Body.Up * (Down + MaxSag);
				// Nor does a sleeve travel far along the arm: a loose one, after the arms had been
				// raised, stayed gathered at the elbow for seconds and left the forearm bare.
				if (ArmW[i] > 0.5f)
				{
					const V3 Ax = BoneAxis[ArmBone[i]];
					const float Al = Dot(Off, Ax), Lim = MaxSlide * Body.Unit();
					if (FMath::Abs(Al) > Lim) Off -= Ax * (Al - FMath::Clamp(Al, -Lim, Lim));
				}
				if (Off.SizeSquared() > M * M) Off = Normalized(Off) * M;
				P = T + Off;
				// A sleeve goes round the arm: no part of it may cross to the other side of the arm from
				// where it is cut to be. An arm swung fast, or turned towards the camera, went through
				// the sleeve's wall, and then the collisions held the sleeve beside the arm for good.
				// Nor may it lie flat through the arm's middle: after a turn whole sleeves hung like that
				// beside the bare forearm, until the arms were next crossed.
				if (ArmW[i] > 0.9f)
				{
					const int b = ArmBone[i];
					const V3 Rt = ProjectOnPlane(T - BoneOrigin[b], BoneAxis[b]);
					const float Rl = Rt.Size();
					if (Rl > 0.03f)                              // (at the crook of the elbow a side means nothing)
					{
						const float Side = Dot(P - BoneOrigin[b], Rt) / Rl;
						// (but in the crook of a bent elbow the cloth is squeezed: held off there, it tore)
						const float FromElbow = FMath::Abs(Dot(T - BoneOrigin[b < 4 ? b + 2 : b], BoneAxis[b])) / Unit;
						const float Least = (1.f - Bend[b & 1] * (1.f - Ramp(0.06f, 0.14f, FromElbow))) * 0.7f * FMath::Min((b < 4 ? UpperArmR : ForearmR) * Unit, Rl) * Ramp(0.03f, 0.045f, Rl);
						if (Side < Least) { const V3 Back = Rt * ((Least - Side) / Rl); P += Back; Prev[i] += Back; }
					}
				}
				X[i] = P;
			}
			Unfold();
		}
		CoverClothes(Dt);
		UpdateRenderMesh();
		if (Trims.IsValid()) Trims->Update(Shown, SimN);
		LastStepMs = float((FPlatformTime::Seconds() - T0) * 1000.0);
	}

	void FClothGarment::StartLetOut()
	{
		const int N = X.Num();
		if (Let.Num() != N || LetTo.Num() != N) { Let.Init(V3::ZeroVector, N); LetTo.Init(V3::ZeroVector, N); LetT = 0; }
		// (no new picture, a camera that stalls: as it was)
		if (!Picture.Px || Picture.W * Picture.H <= 0 || Picture.Px->Num() < Picture.W * Picture.H || Picture.T == LetT || LetJob.IsValid()) return;
		bLetFirst |= LetT == 0;
		LetT = Picture.T;
		TSharedPtr<FLetIn> In = MakeShared<FLetIn>();
		In->Px = *Picture.Px; In->Picture = Picture; In->X = X; In->Mesh = LetMesh;
		In->R = Body.Right; In->U = Body.Up; In->F = Body.Fwd; In->ShC = Body.ShC; In->Unit = Body.Unit(); In->Speed = LetSpeed;
		static const int Id[2][3] = { { LM::LShoulder, LM::LElbow, LM::LWrist }, { LM::RShoulder, LM::RElbow, LM::RWrist } };
		for (int s = 0; s < 2; s++)
		{
			for (int k = 0; k < 3; k++) In->Arm[s][k] = Body.J[Id[s][k]];
			In->Arm[s][3] = (Body.J[s == 0 ? LM::LIndex : LM::RIndex] + Body.J[s == 0 ? LM::LPinky : LM::RPinky]) * 0.5f;
		}
		In->Sleeve = Spec.bTank ? 0.f : Spec.Sleeve;
		LetJob = Async(EAsyncExecution::ThreadPool, [In]() { return LetOut(*In); });
	}

	void FClothGarment::CoverClothes(float Dt)
	{
		const int N = X.Num();
		const V3 R = Body.Right, U = Body.Up, F = Body.Fwd;
		LetAge += Dt;
		// Worked out on another thread (3 ms) while the cloth was simulated, and shown with the picture
		// it belongs to: a frame later the garment would move over a picture that stands still.
		if (LetJob.IsValid() && LetJob.WaitFor(FTimespan::FromMilliseconds(6.0)))
		{
			TArray<V3> Got = LetJob.Get();
			LetJob.Reset();
			if (Got.Num() == N)
			{
				LetTo = MoveTemp(Got);
				if (bLetFirst) Let = LetTo;
				bLetFirst = false;
				// At rest it follows slowly, which hides the mask's own flicker; in a fast turn, where
				// centimetres are missing at once, almost with the picture.
				static const int Ends[8] = { LM::LShoulder, LM::RShoulder, LM::LElbow, LM::RElbow, LM::LWrist, LM::RWrist, LM::LHip, LM::RHip };
				float Moved = 0.f;
				for (int k = 0; k < 8; k++) { Moved = FMath::Max(Moved, V3::Distance(Body.J[Ends[k]], LetJ[k])); LetJ[k] = Body.J[Ends[k]]; }
				const float Age = FMath::Clamp(LetAge, 0.005f, 0.1f), V = Moved / Age;
				LetAge = 0.f;
				LetSpeed += (V - LetSpeed) * (1.f - FMath::Exp(-Age / (V > LetSpeed ? 0.03f : 0.3f)));
				const float T = FMath::Lerp(LetRest, LetMoving, Ramp(0.1f, 0.5f, LetSpeed));
				const float Grow = 1.f - FMath::Exp(-Age / T), Shrink = 1.f - FMath::Exp(-Age / FMath::Max(T, 0.07f));
				for (int i = 0; i < N; i++) Let[i] += (LetTo[i] - Let[i]) * (LetTo[i].SizeSquared() > Let[i].SizeSquared() ? Grow : Shrink);
			}
		}
		Shown.SetNumUninitialized(N, EAllowShrinking::No);
		for (int i = 0; i < N; i++) Shown[i] = X[i] + R * Let[i].X + U * Let[i].Y + F * Let[i].Z;
	}

	/**
	 * The user's own shirt is seldom where the garment's cut puts it: it stands off the body, and
	 * tracked shoulders and arms are a few centimetres out. Where the picture still shows it (or,
	 * under a long sleeve, a bare arm) outside the garment, the nearest cloth is let out over it, and
	 * the cloth around that evenly less. Only what is drawn moves: the simulation knows nothing of it.
	 */
	TArray<V3> FClothGarment::LetOut(const FLetIn& In)
	{
		const int N = In.X.Num();
		TArray<V3> Out;
		Out.Init(V3::ZeroVector, N);
		const FPicture& Picture = In.Picture;
		const int W = Picture.W, H = Picture.H;
		const TArray<uint8>& Px = In.Px;
		const TArray<int32>& EA = In.Mesh->EA; const TArray<int32>& EB = In.Mesh->EB; const TArray<float>& InvDeg = In.Mesh->InvDeg;
		const V3 R = In.R, U = In.U, F = In.F;
		TArray<V3> LetWant, LetA, LetB;
		TArray<V2> LetUV, Pull;
		TArray<uint8> Drawn;
		TArray<int32> Near;
		// ---- the garment as simulated, drawn into the picture
		LetUV.SetNumUninitialized(N, EAllowShrinking::No);
		for (int i = 0; i < N; i++)
		{
			V2 uv;
			LetUV[i] = ProjectRows(Picture.Rows, In.X[i] - Picture.Shift, uv) ? V2(uv.X * W - 0.5f, uv.Y * H - 0.5f) : V2(-1e4f, -1e4f);
		}
		// a pixel right and a pixel down, in the body's coordinates, and its size at the body
		const V3 Sight = Normalized(In.ShC - Picture.CamPos);
		const V3 Dx = Normalized(ProjectOnPlane(V3(Picture.Rows[0].X, Picture.Rows[0].Y, Picture.Rows[0].Z), Sight));
		const V3 Dy = Normalized(ProjectOnPlane(V3(Picture.Rows[1].X, Picture.Rows[1].Y, Picture.Rows[1].Z), Sight));
		V2 P0, P1;
		if (!ProjectRows(Picture.Rows, In.ShC, P0) || !ProjectRows(Picture.Rows, In.ShC + Dx * 0.1f, P1)) P1 = P0 + V2(0.1f, 0.f);
		const float PxM = 0.1f / FMath::Max((P1.X - P0.X) * W, 1.f);
		Drawn.Init(0, W * H);
		// (only the garment's part of the picture, and as far around it as it may be let out)
		const int Far = FMath::CeilToInt(MaxLet / PxM);
		int X0 = W, X1 = -1, Y0 = H, Y1 = -1;
		for (const V2& p : LetUV)
			if (p.X > -1e3f) { X0 = FMath::Min(X0, int(p.X)); X1 = FMath::Max(X1, int(p.X)); Y0 = FMath::Min(Y0, int(p.Y)); Y1 = FMath::Max(Y1, int(p.Y)); }
		X0 = FMath::Max(X0 - 2 * Far - 2, 0); X1 = FMath::Min(X1 + 2 * Far + 2, W - 1);
		Y0 = FMath::Max(Y0 - 2 * Far - 2, 0); Y1 = FMath::Min(Y1 + 2 * Far + 2, H - 1);
		if (X0 >= X1 || Y0 >= Y1) return Out;
		const TArray<int32>& Tris = In.Mesh->Tris;
		for (int t = 0; t + 2 < Tris.Num(); t += 3)
		{
			const V2 a = LetUV[Tris[t]], b = LetUV[Tris[t + 1]], c = LetUV[Tris[t + 2]];
			if (FMath::Min3(a.X, b.X, c.X) < -1e3f) continue;
			const int x0 = FMath::Max(FMath::CeilToInt(FMath::Min3(a.X, b.X, c.X)), 0), x1 = FMath::Min(FMath::FloorToInt(FMath::Max3(a.X, b.X, c.X)), W - 1);
			const int y0 = FMath::Max(FMath::CeilToInt(FMath::Min3(a.Y, b.Y, c.Y)), 0), y1 = FMath::Min(FMath::FloorToInt(FMath::Max3(a.Y, b.Y, c.Y)), H - 1);
			const float Ar = (b.X - a.X) * (c.Y - a.Y) - (b.Y - a.Y) * (c.X - a.X), S = Ar < 0.f ? -1.f : 1.f;
			for (int y = y0; y <= y1; y++)
				for (int x = x0; x <= x1; x++)
					if (S * ((b.X - a.X) * (y - a.Y) - (b.Y - a.Y) * (x - a.X)) >= 0.f && S * ((c.X - b.X) * (y - b.Y) - (c.Y - b.Y) * (x - b.X)) >= 0.f
						&& S * ((a.X - c.X) * (y - c.Y) - (a.Y - c.Y) * (x - c.X)) >= 0.f) Drawn[y * W + x] = 1;
		}
		// ---- for every pixel the garment's nearest one (two passes over the picture)
		Near.SetNumUninitialized(W * H, EAllowShrinking::No);
		for (int i = 0; i < W * H; i++) Near[i] = Drawn[i] ? i : -1;
		auto Try = [&](int x, int y, int xo, int yo)
		{
			if (xo < X0 || xo > X1 || yo < Y0 || yo > Y1) return;
			const int o = Near[yo * W + xo]; int& n = Near[y * W + x];
			if (o < 0) return;
			auto D2 = [&](int q) { const int dx = q % W - x, dy = q / W - y; return dx * dx + dy * dy; };
			if (n < 0 || D2(o) < D2(n)) n = o;
		};
		for (int y = Y0; y <= Y1; y++)
		{
			for (int x = X0; x <= X1; x++) if (!Drawn[y * W + x]) { Try(x, y, x - 1, y); Try(x, y, x, y - 1); Try(x, y, x - 1, y - 1); Try(x, y, x + 1, y - 1); }
			for (int x = X1 - 1; x >= X0; x--) if (!Drawn[y * W + x]) Try(x, y, x + 1, y);
		}
		for (int y = Y1; y >= Y0; y--)
		{
			for (int x = X1; x >= X0; x--) if (!Drawn[y * W + x]) { Try(x, y, x + 1, y); Try(x, y, x, y + 1); Try(x, y, x + 1, y + 1); Try(x, y, x - 1, y + 1); }
			for (int x = X0 + 1; x <= X1; x++) if (!Drawn[y * W + x]) Try(x, y, x - 1, y);
		}
		// ---- the arms in the picture, as far as the sleeves should reach
		V2 Arm[2][3]; float Len[2], Bone[2][2]; bool bArm[2];
		for (int s = 0; s < 2; s++)
		{
			bArm[s] = In.Sleeve > 0.f;
			const V3 S = In.Arm[s][0], E = In.Arm[s][1], Wr = In.Arm[s][2];
			const float L1 = V3::Distance(S, E), L2 = V3::Distance(E, Wr), Cuff = FMath::Max(Clamp01(In.Sleeve) * (L1 + L2) - 0.02f, 0.f);
			const V3 End = Cuff <= L1 ? LerpV(S, E, Cuff / FMath::Max(L1, 1e-4f)) : LerpV(E, Wr, (Cuff - L1) / FMath::Max(L2, 1e-4f));
			const V3 P3[3] = { S, Cuff <= L1 ? LerpV(S, End, 0.5f) : E, End };
			for (int k = 0; k < 2; k++) Bone[s][k] = V3::Distance(P3[k], P3[k + 1]);
			for (int k = 0; k < 3; k++) { V2 uv; bArm[s] &= ProjectRows(Picture.Rows, P3[k] - Picture.Shift, uv); Arm[s][k] = V2(uv.X * W, uv.Y * H); }
			// (with the forearm pointed at the camera the arm is behind its own hand: the skin seen there is the hand's)
			if (Dot(Wr - E, Sight) < 0.f && (Arm[s][2] - Arm[s][1]).Size() * PxM < 0.6f * Bone[s][1]) bArm[s] = false;
			Len[s] = 0.075f * In.Unit / PxM;
		}
		// (a hand is not for a cuff to cover, wherever it is held)
		V2 Hand[2][2];
		for (int s = 0; s < 2; s++)
			for (int k = 0; k < 2; k++)
			{
				V2 uv;
				const V3 Wr = In.Arm[s][2];
				bArm[s] &= ProjectRows(Picture.Rows, Wr + (In.Arm[s][3] - Wr) * (k == 0 ? 0.f : 2.f) - Picture.Shift, uv);
				Hand[s][k] = V2(uv.X * W, uv.Y * H);
			}
		auto OnArm = [&](int x, int y)
		{
			const V2 p(x + 0.5f, y + 0.5f);
			for (int s = 0; s < 2; s++)
			{
				const V2 ab = Hand[s][1] - Hand[s][0];
				const float t = Clamp01(V2::DotProduct(p - Hand[s][0], ab) / FMath::Max(ab.SizeSquared(), 1e-3f));
				if (bArm[s] && (p - Hand[s][0] - ab * t).SizeSquared() < Len[s] * Len[s]) return false;
			}
			for (int s = 0; s < 2; s++)
				for (int k = 0; bArm[s] && k < 2; k++)
				{
					const V2 a = Arm[s][k], ab = Arm[s][k + 1] - a;
					const float t = V2::DotProduct(p - a, ab) / FMath::Max(ab.SizeSquared(), 1e-3f);
					if (t < 0.f && k == 0) continue;
					if (t > 1.f && k == 1) continue;         // past the cuff: the hand's
					// (a bent elbow is tracked up to 10 cm inside its outer edge)
					const float Reach2 = Len[s] * (1.f + 0.47f * (k == 0 ? Clamp01(t) : 1.f - Clamp01(t)));
					if ((p - a - ab * Clamp01(t)).SizeSquared() < Reach2 * Reach2) return true;
				}
			return false;
		};
		// ---- what still shows, as a pull on the garment's nearest edge
		Pull.Init(V2::ZeroVector, W * H);
		const int Reach = 2;
		// Just past its edge: further, shoulders and sleeves looked padded. In a fast move, where the
		// cloth is let out a moment after the picture, as much further as the shirt gets in that moment.
		const float More = 1.f + (0.0025f + FMath::Clamp(0.02f * (In.Speed - 0.3f), 0.f, 0.015f)) / PxM;
		int Any = 0;
		for (int y = FMath::Max(Y0, 1); y <= FMath::Min(Y1, H - 2); y++)
			for (int x = FMath::Max(X0, 1); x <= FMath::Min(X1, W - 2); x++)
			{
				const int i = y * W + x;
				const uint8 v = Px[i];
				if (Drawn[i] || Near[i] < 0 || v < 128) continue;
				const bool bWorn = v < 158;
				if (!bWorn && (v < 228 || !OnArm(x, y))) continue;
				if (bWorn && (Px[i - 1] < 128 || Px[i + 1] < 128) && (Px[i - 1] > 175 || Px[i + 1] > 175)) continue;   // the blurred edge between skin and the room
				const int nx = Near[i] % W, ny = Near[i] / W;
				V2 d(float(x - nx), float(y - ny));
				const float L = d.Size();
				if (L > 2.f * Far) continue;
				d *= FMath::Min(L + More, float(Far)) / L;
				for (int oy = FMath::Max(ny - Reach, 0); oy <= FMath::Min(ny + Reach, H - 1); oy++)
					for (int ox = FMath::Max(nx - Reach, 0); ox <= FMath::Min(nx + Reach, W - 1); ox++)
						if (V2& p = Pull[oy * W + ox]; d.SizeSquared() > p.SizeSquared()) p = d;
				Any++;
			}
		// ---- on the cloth: held there, easing off over the cloth around
		LetWant.Init(V3::ZeroVector, N);
		if (Any > 0)
		{
			for (int i = 0; i < N; i++)
			{
				const int x = FMath::RoundToInt(LetUV[i].X), y = FMath::RoundToInt(LetUV[i].Y);
				if (x < 0 || y < 0 || x >= W || y >= H) continue;
				const V2 p = Pull[y * W + x];
				if (p.X != 0.f || p.Y != 0.f) LetWant[i] = (Dx * p.X + Dy * p.Y) * PxM;
			}
			auto Spread = [&](TArray<V3>& To, const TArray<V3>& Hold)
			{
				To = Hold;
				for (int It = 0; It < 14; It++)
				{
					LetB.Init(V3::ZeroVector, N);
					for (int k = 0; k < EA.Num(); k++) { LetB[EA[k]] += To[EB[k]]; LetB[EB[k]] += To[EA[k]]; }
					for (int i = 0; i < N; i++)
					{
						const V3 Avg = LetB[i] * (InvDeg[i] * 0.97f);
						To[i] = Hold[i].IsZero() ? Avg : LerpU(Avg, Hold[i], 0.5f);
					}
				}
			};
			Spread(LetA, LetWant);
			// (evening it out takes some of it back where it is needed: asked for again, once)
			TArray<V3> Again;
			Again.SetNumUninitialized(N);
			for (int i = 0; i < N; i++) Again[i] = LetWant[i].IsZero() ? LetWant[i] : LetWant[i] * 2.f - LetA[i];
			LetWant = Again;
			Spread(LetA, LetWant);
			// Cloth hangs from where it stands out furthest: below the hem of the user's own shirt it
			// does not turn back in to the hips, which made a step in the garment's side. Nor does a
			// sleeve below the end of their own short one, where it stood out in a bulge under the
			// shoulder; that comes back to the arm by the elbow.
			TArray<float> Side;
			Side.SetNumUninitialized(N);
			for (int i = 0; i < N; i++) Side[i] = Dot(LetA[i], Dx);
			const TArray<float>& Torso = In.Mesh->Torso;
			// (how far each vertex of a sleeve lies to the right of its arm in the picture: only the side that
			// stands out hangs, or the inner one came away from the body with it and left the user's shirt between)
			TArray<float> Beside;
			Beside.Init(0.f, N);
			for (int i = 0; i < N; i++)
			{
				if (Torso[i] > 0.5f) continue;
				float Best = 1e9f;
				for (int s = 0; s < 2; s++)
					for (int k = 0; k < 2; k++)
					{
						const V3 a = In.Arm[s][k], ab = In.Arm[s][k + 1] - a;
						const V3 o = In.X[i] - a - ab * Clamp01(Dot(In.X[i] - a, ab) / FMath::Max(ab.SizeSquared(), 1e-6f));
						if (o.SizeSquared() < Best) { Best = o.SizeSquared(); Beside[i] = Dot(o, Dx); }
					}
			}
			for (int It = 0; It < 24; It++)
				for (int k = 0; k < EA.Num(); k++)
				{
					int a = EA[k], b = EB[k];
					const V3 E = In.X[a] - In.X[b];
					float Up = Dot(E, U);
					if (Up < 0.f) { Swap(a, b); Up = -Up; }                    // a above b
					if (Up * Up < 0.5f * E.SizeSquared()) continue;
					const float s = Side[a] * FMath::Max(0.985f * FMath::Min(Torso[a], Torso[b]), 0.96f * (1.f - FMath::Max(Torso[a], Torso[b])) * Ramp(-0.01f, 0.025f, Side[a] < 0.f ? -Beside[b] : Beside[b]));
					if (FMath::Abs(s) > FMath::Abs(Side[b])) Side[b] = s;
				}
			for (int i = 0; i < N; i++) LetA[i] += Dx * (Side[i] - Dot(LetA[i], Dx));
			for (int It = 0; It < 3; It++)
			{
				LetB.Init(V3::ZeroVector, N);
				for (int k = 0; k < EA.Num(); k++) { LetB[EA[k]] += LetA[EB[k]]; LetB[EB[k]] += LetA[EA[k]]; }
				for (int i = 0; i < N; i++) if (Torso[i] > 0.5f || It == 0) LetA[i] = LerpU(LetA[i], LetB[i] * InvDeg[i], 0.5f);
			}
			for (int i = 0; i < N; i++)
			{
				V3 D = LetA[i];
				const float Most = MaxLet * In.Mesh->Give[i];
				if (D.SizeSquared() > Most * Most) D = Normalized(D) * Most;
				Out[i] = V3(Dot(D, R), Dot(D, U), Dot(D, F));
			}
		}
		return Out;
	}

	void FClothGarment::UpdateRenderMesh()
	{
		// normals on the welded mesh, so UV seams don't show in the shading
		GarmentMesher::Normals(Shown, Data->Tris, SimN);
		const TArray<int32>& ToSim = Data->RenderToSim;
		Shade();
		for (int r = 0; r < ToSim.Num(); r++)
		{
			const int i = ToSim[r];
			BodySection.Pos[r] = Shown[i]; BodySection.Nrm[r] = SimN[i];
			BodySection.Col[r] = FColor(uint8(Ao[i] * 255.f + 0.5f), uint8(EdgeDist[i] * 255.f + 0.5f), 255, 255);
		}
		Tangents(BodySection);
		// ribbed bands: a layer just above the cloth
		constexpr float Lift = 0.0025f;
		for (int r = 0; r < Data->RibVerts.Num(); r++)
		{
			const FGarmentMeshData::FRibVert& V = Data->RibVerts[r];
			const V3 n = Normalized(LerpU(SimN[V.A], SimN[V.B], V.T));
			RibSection.Pos[r] = LerpU(Shown[V.A], Shown[V.B], V.T) + n * Lift;
			RibSection.Nrm[r] = n;
		}
		if (RibSection.Tris.Num() > 0) Tangents(RibSection);
	}

	/**
	 * How open each vertex is, for the material: darker in the valleys of folds (its neighbours lie
	 * on the side its normal points to) and where a body part is close in front of it, as under an
	 * arm. Eased over a few frames, so it doesn't flicker with the solver.
	 */
	void FClothGarment::Shade()
	{
		const int N = Shown.Num();
		if (Lap.Num() != N || Ao.Num() != N || InvDeg.Num() != N) return;
		for (V3& l : Lap) l = V3::ZeroVector;
		for (int k = 0; k < EA.Num(); k++)
		{
			const V3 D = Shown[EB[k]] - Shown[EA[k]];
			Lap[EA[k]] += D; Lap[EB[k]] -= D;
		}
		const float InvEdge = 1.f / FMath::Max(MeanEdge, 1e-3f);
		constexpr float Reach = 0.12f;
		for (int i = 0; i < N; i++)
		{
			const V3 P = Shown[i], Nn = SimN[i];
			float A = 1.f - FMath::Clamp(Dot(Lap[i], Nn) * InvDeg[i] * InvEdge * 1.6f, -0.06f, 0.35f);
			auto Occlude = [&](const FCapsuleB& C)
			{
				const V3 To = C.Closest(P) - P;
				const float D2 = To.SizeSquared(), Lim = C.r + Reach;
				if (D2 > Lim * Lim || D2 < 1e-8f) return;
				const float D = FMath::Sqrt(D2), Facing = Dot(Nn, To) / D;
				if (Facing <= 0.f) return;                                   // behind the cloth: the body part it lies on
				const float Solid = FMath::Min(C.r / D, 1.f);
				A *= 1.f - 0.65f * Facing * Solid * Solid * Clamp01((Lim - D) / Reach * 2.f);
			};
			for (int c = 0; c < Colliders.Num(); c++) if (c != FirstLimb) Occlude(Colliders[c]);   // torso levels, arms and neck (not the shoulder line under the cloth)
			Ao[i] += (FMath::Clamp(A, 0.3f, 1.f) - Ao[i]) * 0.35f;
		}
	}

	/** Per-vertex tangent along the fabric's u direction, with handedness. */
	void FClothGarment::Tangents(FMeshSection& Sec)
	{
		const TArray<V3>& P = Sec.Pos;
		TAcc.Init(V3::ZeroVector, P.Num());
		BAcc.Init(V3::ZeroVector, P.Num());
		const TArray<int32>& Rt = Sec.Tris; const TArray<V2>& UV = Sec.UV;
		for (int t = 0; t < Rt.Num(); t += 3)
		{
			const int i0 = Rt[t], i1 = Rt[t + 1], i2 = Rt[t + 2];
			const V3 E1 = P[i1] - P[i0], E2 = P[i2] - P[i0];
			const V2 D1 = UV[i1] - UV[i0], D2 = UV[i2] - UV[i0];
			const float Det = D1.X * D2.Y - D2.X * D1.Y;
			if (FMath::Abs(Det) < 1e-12f) continue;
			const float Inv = 1.f / Det;
			const V3 T = (E1 * D2.Y - E2 * D1.Y) * Inv, B = (E2 * D1.X - E1 * D2.X) * Inv;
			TAcc[i0] += T; TAcc[i1] += T; TAcc[i2] += T;
			BAcc[i0] += B; BAcc[i1] += B; BAcc[i2] += B;
		}
		for (int r = 0; r < P.Num(); r++)
		{
			const V3 n = Sec.Nrm[r];
			V3 T = TAcc[r] - n * Dot(n, TAcc[r]);
			if (T.SizeSquared() < 1e-12f) T = Cross(n, FMath::Abs(n.Y) < 0.9f ? VUp : VRight);
			T = Normalized(T);
			const float W = Dot(Cross(n, T), BAcc[r]) < 0.f ? -1.f : 1.f;
			Sec.Tan[r] = V4(T.X, T.Y, T.Z, W);
		}
	}
}
