#pragma once

#include "GarmentTrims.h"
#include "GarmentAsset.h"
#include "Async/Future.h"

namespace ReflectAR
{
	/**
	 * A garment simulated as cloth. The seamless mesh from GarmentMesher is skinned to six bones
	 * driven by the tracked skeleton; that skinned shape is the "body-fitted" target. An XPBD
	 * solver then simulates the fabric: inextensible stretch, soft compression (so slack buckles into
	 * folds), bending, gravity, inertia, damping and collisions against the user's body (a torso of
	 * elliptical sections plus limb capsules). The garment is cut with real ease, sewn to the body's
	 * motion only at the yoke, collar and sleeve caps, and hangs free from there: the drape comes
	 * from the cloth resting on the body, with a leash to the skinned target as a safety limit.
	 *
	 * The solver runs on the welded mesh. What is drawn (BodySection) is a copy split along the UV
	 * seams, with normals from the welded mesh (no shading seams) and tangents for the normal map,
	 * plus the front closure (Trims) riding on it. Pure C++: AReflectARMirror uploads the sections.
	 */
	/** The person mask with skin and the user's own clothes told apart, and how the body projects into it. */
	struct FPicture
	{
		const TArray<uint8>* Px = nullptr;
		int W = 0, H = 0;
		double T = 0;                     // its capture time: a new picture has another
		FVector4f Rows[3];
		V3 CamPos = V3::ZeroVector, Shift = V3::ZeroVector;      // the viewpoint; how far the body has moved since
	};

	class FClothGarment
	{
	public:
		FClothGarment(const FGarmentSpec& InSpec, const FBodyRig& InBody) : Spec(InSpec), Body(InBody) {}

		const FGarmentSpec& Spec;
		int Substeps = 8;                 // small steps keep the fabric from stretching
		float Swing = 0.5f, SwingTime = 0.2f;   // share of the body's changes of speed the cloth feels as inertia, and the time (s) they are evened out over
		float Alpha = 1.f;

		float LastBuildMs = 0, LastStepMs = 0;
		V3 Fall = V3(0.f, -1.f, 0.f);          // which way things fall, in body coords (not -y when the mirror leans)
		int RebuildCount = 0;
		int VertexCount() const { return X.Num(); }
		bool HasMesh() const { return bHasMesh; }

		FMeshSection BodySection;
		FMeshSection RibSection;          // ribbed collar / hem / cuffs, empty if the garment has none
		TSharedPtr<FGarmentTrims> Trims;

		/** Start (re)generating this garment for the current body if needed. Cheap; call every frame. */
		void Prepare(double Now);
		/** Simulates one frame and refreshes BodySection / Trims. */
		void Step(float Dt, double Now);
		/** What the camera sees of the user, for the next Step (null Px: nothing). */
		FPicture Picture;
		/** The body has jumped (tracking was lost for a moment): the next Step moves the cloth all the way with it. */
		void Carried() { bCarried = true; }
		/** True once after a new mesh was swapped in: its sections must be re-created. */
		bool ConsumeTopologyChanged() { const bool b = bTopologyChanged; bTopologyChanged = false; return b; }

		/** How far the cloth may stand off the body (ease plus drape), with a little to spare. */
		float Room() const { return (Spec.Ease + 0.03f * Spec.Drape + 0.01f) * Body.Unit(); }
		/** How far the neck stands forward (or aside) of the middle of the shoulders at a collar's rim, metres. */
		V3 NeckLean = V3::ZeroVector;
		/** Where the garment covers the torso: its torso and shoulder colliders grown by Room(). */
		void Outline(TArray<FCapsuleB>& Into) const;

	private:
		struct FBuilt
		{
			FRestSkeleton Skel;
			TSharedPtr<FGarmentMeshData> Data;
			TArray<float> MaxDist, SkinK, ERest, BRest;
			TArray<int32> EA, EB, BA, BB;
			float Ms = 0, MeanEdge = 0.02f;
			bool bAuthored = false;
			TArray<float> EdgeDist, InvDeg;
		};
		static TSharedPtr<FBuilt> Generate(FRestSkeleton Skel, const FGarmentSpec* Spec, TSharedPtr<const FGarmentAsset> Asset);
		void ApplyPending(double Now);
		bool Drifted() const;
		void SkinTargets();
		void EaseRefit(float Dt);
		void BuildColliders();
		bool CollideTorso(V3& P, V3& OutN) const;
		void UpdateRenderMesh();
		void StartLetOut();
		void CoverClothes(float Dt);
		void Tangents(FMeshSection& Sec);

		const FBodyRig& Body;
		TSharedPtr<FGarmentMeshData> Data;
		FRestSkeleton Built;
		bool bHasMesh = false, bSimInit = false, bTopologyChanged = false, bAuthored = false, bCarried = false;
		TFuture<TSharedPtr<FBuilt>> Pending;
		double DriftSince = -1, LastApplied = -100, FirstApplied = -100, LastStep = -100;

		// simulation state
		TArray<V3> X, Prev, Target, LastTarget;
		TArray<V3> BodyVel;                                       // per vertex: how fast the body carries it, evened out (m/s)
		TArray<V3> Carry;                                         // after a refit: old targets less the new ones, in the body's axes
		static constexpr float UpperArmR = 0.043f, ForearmR = 0.036f;   // the arm in a sleeve, of the body's unit
		static constexpr float RefitTime = 0.8f;                  // s over which a refit is eased in
		float RefitAge = RefitTime;
		TArray<float> ERestFrom, ERestTo, BRestFrom, BRestTo;
		TArray<float> MaxDist, SkinK, ERest, BRest;
		TArray<float> SkinBlend;                                  // per vertex, this Step: the pull to the body per substep (from SkinK)
		TArray<int32> EA, EB, BA, BB;
		FFrame RestFrames[6];
		FAffine SkinM[6], LastM[6];
		V3 BoneAxis[6];                                           // each bone's direction now (the arms': along the arm)
		float SimDt = 1.f / 60.f, LastH = 0.f;                    // s: the frame time the solver runs at, and its last substep
		TArray<float> ArmW;                                       // per vertex: how much of it is sleeve
		TArray<uint8> ArmBone;                                    // and the arm bone it mostly follows
		struct FDownArm { int32 a, b; float Along, Fore; uint8 Side; };   // an edge of a sleeve, a nearer the hand
		TArray<FDownArm> DownArm;
		static constexpr float MaxSlide = 0.03f;                  // how far a sleeve may slide along the arm (m, at unit size)
		static constexpr float Gather = 0.3f;                     // how short a sleeve may gather along the arm, of its cut
		TArray<FCapsuleB> Colliders;
		TArray<V3> ColCenter;
		TArray<float> ColBound;
		V3 BoneOrigin[6];                                         // where each bone starts now (the arms': shoulder, elbow)
		static constexpr int TorsoRows = 48, FirstLimb = 5;       // Colliders[0..4]: torso levels, for Outline() only
		static constexpr float Thick = 0.004f, Friction = 0.3f;
		static constexpr float RubTorso = 170.f, RubSleeve = 50.f;  // rubbing inside the fabric (1/s)
		static constexpr float MaxSag = 0.012f;                   // how far the cloth may hang below its cut (m)
		// the torso's section per height: half-width, centre forward of the joints, half-depth behind
		// it and in front of it (at FBodyMould's columns: the front follows the mould of the body)
		struct FTorsoRows
		{
			float A[TorsoRows] = {}, C[TorsoRows] = {}, B[TorsoRows] = {}, F[TorsoRows][FBodyMould::Cols] = {};
			float T0 = 0, T1 = 1;
			static FTorsoRows Blend(const FTorsoRows& a, const FTorsoRows& b, float K)
			{
				FTorsoRows o;
				for (int k = 0; k < TorsoRows; k++)
				{
					o.A[k] = FMath::Lerp(a.A[k], b.A[k], K); o.B[k] = FMath::Lerp(a.B[k], b.B[k], K); o.C[k] = FMath::Lerp(a.C[k], b.C[k], K);
					for (int c = 0; c < FBodyMould::Cols; c++) o.F[k][c] = FMath::Lerp(a.F[k][c], b.F[k][c], K);
				}
				o.T0 = FMath::Lerp(a.T0, b.T0, K); o.T1 = FMath::Lerp(a.T1, b.T1, K);
				return o;
			}
		};
		FTorsoRows Torso, TorsoFrom, TorsoTo;                     // in use; before and after the refit being eased in
		float TorsoScale = 1;
		V3 TorsoR[TorsoRows];

		// render mesh (split at UV seams)
		TArray<V3> SimN, TAcc, BAcc;

		// Letting out: how far each vertex is drawn from where it is simulated, so that the garment
		// covers the clothes the user came in (body axes; now, and what the last picture asks for)
		TArray<V3> Let, LetTo, Shown;
		struct FLetMesh { TArray<int32> Tris, EA, EB; TArray<float> InvDeg, Give, Torso; };     // (Give: how much of MaxLet a vertex may take; Torso: 0 on a sleeve)
		struct FLetIn
		{
			TArray<uint8> Px;
			FPicture Picture;
			TArray<V3> X;
			TSharedPtr<const FLetMesh> Mesh;
			V3 R, U, F, ShC, Arm[2][4];
			float Unit = 1, Sleeve = 0, Speed = 0;
		};
		static TArray<V3> LetOut(const FLetIn& In);
		TSharedPtr<const FLetMesh> LetMesh;
		TFuture<TArray<V3>> LetJob;
		bool bLetFirst = false;
		double LetT = 0;
		V3 LetJ[8] = {};                                          // the joints a step ago, and how fast the fastest moves (m/s)
		float LetSpeed = 0, LetAge = 0;
		static constexpr float MaxLet = 0.07f, LetRest = 0.3f, LetMoving = 0.015f;    // m; s

		// shading data per simulated vertex: 0..1 over EdgeBand from an edge of the cloth; 1 / its
		// number of neighbours; how open it is (creases and the cloth under an arm are darker)
		TArray<float> EdgeDist, InvDeg, Ao;
		TArray<V3> Lap;
		float MeanEdge = 0.02f;
		void Shade();

	public:
		/** Width of the band along every edge of the garment that EdgeDist (vertex colour G) spans, m. */
		static constexpr float EdgeBand = 0.06f;
	};
}
