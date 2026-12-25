#include "BodyProxy.h"
#include "ClothGarment.h"

namespace ReflectAR
{
	// extra radius of exposed parts (m, for a 0.36 m shoulder span); the mask trims it back
	static constexpr float ArmMargin = 0.03f, HandMargin = 0.035f, HeadMargin = 0.05f;
	// how much further from the viewer the torso, thighs and sleeved arms are drawn (m, same span)
	static constexpr float SetBack = 0.04f;
	// least mask values of a part's own pixels (perception/parts.py: 255 skin, 235 an arm's, 200 hair and trousers, 165 undecided, 150 the user's shirt)
	static constexpr float NotClothes = 0.69f, NotClothesNorHair = 0.89f, NotAnArm = 0.96f;

	struct FLegSeg { int a, b; float r; };
	static const FLegSeg LegSegs[4] =
	{
		{ LM::LHip, LM::LKnee, 0.07f }, { LM::RHip, LM::RKnee, 0.07f }, { LM::LKnee, LM::LAnkle, 0.055f }, { LM::RKnee, LM::RAnkle, 0.055f },
	};

	/** Unit capsule like Unity's primitive: radius 0.5, 2 tall along Y. Or a sphere of radius 0.5. */
	static void UnitShape(bool bSphere, TArray<V3>& V, TArray<V3>& N, TArray<int32>& T)
	{
		constexpr int Seg = 16, Rings = 5;                   // rings per hemisphere
		// latitude rows from the top pole to the bottom pole; a capsule splits at the equator
		TArray<float> Lat, Off;
		for (int i = 0; i <= Rings; i++) { Lat.Add(HALF_PI * (1.f - i / float(Rings))); Off.Add(bSphere ? 0.f : 0.5f); }
		for (int i = 0; i <= Rings; i++) { Lat.Add(-HALF_PI * i / float(Rings)); Off.Add(bSphere ? 0.f : -0.5f); }
		const int Rows = Lat.Num();
		for (int r = 0; r < Rows; r++)
			for (int s = 0; s <= Seg; s++)
			{
				const float Lon = 2.f * PI * s / Seg, cl = FMath::Cos(Lat[r]);
				const V3 n(cl * FMath::Cos(Lon), FMath::Sin(Lat[r]), cl * FMath::Sin(Lon));
				N.Add(n);
				V.Add(n * 0.5f + V3(0, Off[r], 0));
			}
		for (int r = 0; r + 1 < Rows; r++)
			for (int s = 0; s < Seg; s++)
			{
				const int a = r * (Seg + 1) + s, b = a + 1, c = a + Seg + 1, d = c + 1;
				T.Append({ a, c, b, b, c, d });
			}
	}

	FBodyProxy::FBodyProxy()
	{
		UnitShape(false, CapsuleV, CapsuleN, CapsuleT);
		UnitShape(true, SphereV, SphereN, SphereT);
		Parts[Head].bSphere = Parts[Core(Head)].bSphere = true;
		// fixed topology: hidden parts collapse to a point instead of leaving the mesh
		for (int i = 0; i < Total; i++)
		{
			const TArray<int32>& Tr = Parts[i].bSphere ? SphereT : CapsuleT;
			const int Base = Mesh.Pos.Num(), Nv = Parts[i].bSphere ? SphereV.Num() : CapsuleV.Num();
			for (int t : Tr) Mesh.Tris.Add(Base + t);
			Mesh.Pos.AddZeroed(Nv); Mesh.Nrm.AddZeroed(Nv); Mesh.Tan.AddZeroed(Nv); Mesh.UV.AddZeroed(Nv);
			UV1.AddZeroed(Nv); UV2.AddZeroed(Nv); UV3.AddZeroed(Nv);
		}
	}

	void FBodyProxy::Place(FPart& P, const V3& a, const V3& b, float rx, float rz, const V3& FwdHint)
	{
		const V3 D = b - a;
		const float Len = D.Size();
		if (Len < 1e-4f || rx <= 0.f) { P.Scale = V3::ZeroVector; return; }
		const V3 Up = D / Len;
		V3 F = ProjectOnPlane(FwdHint, Up);
		if (F.SizeSquared() < 1e-4f) F = ProjectOnPlane(VFwd, Up);
		P.F = FFrame::Look((a + b) * 0.5f, Normalized(F), Up);
		P.Scale = V3(rx * 2.f, (Len + 2.f * FMath::Min(rx, rz)) * 0.5f, rz * 2.f);
	}

	void FBodyProxy::PlaceExposed(int i, const V3& a, const V3& b, float rx, float rz, const V3& FwdHint, float m, bool bMasked)
	{
		Place(Parts[Core(i)], a, b, rx, rz, FwdHint);
		if (bMasked) Place(Parts[i], a, b, rx + m, rz + m, FwdHint); else Parts[i].Scale = V3::ZeroVector;
	}

	/** How far a part has moved since the mask was captured (mean of two joints). */
	static V3 Offset(const V3* MaskJ, const V3* J, int a, int b)
	{
		return MaskJ ? ((J[a] - MaskJ[a]) + (J[b] - MaskJ[b])) * 0.5f : V3::ZeroVector;
	}

	void FBodyProxy::Update(const FBodyRig& B, bool bOn, float Sleeve, const V3* MaskJoints, const FClothGarment* Garment, bool bParts)
	{
		bVisible = bOn;
		if (!bOn) return;
		const float u = B.Unit();
		const V3* J = B.J;
		const bool bMasked = MaskJoints != nullptr;
		const float g = bMasked ? u : 0.f;           // without a mask, oversizing would cut holes around the body
		Cover.Reset();
		if (Garment) Garment->Outline(Cover);
		const float Room = Garment ? Garment->Room() : 0.f;

		// ---- under the garment: fitted, never trimmed
		// The torso stand-in only has to hide the garment's far side, so it must stay inside the
		// garment everywhere: it shrinks with a slender build (its narrowest level) but barely grows
		// with a heavy one, whose chest is much shallower than its belly.
		float Pw = 1.1f, Pd = 1.1f;
		for (int k = 1; k < 6; k++) { Pw = FMath::Min(Pw, B.Profile[k]); Pd = FMath::Min(Pd, B.DepthProfile[k]); }
		// kept inside the body the garments are cut on: a yoke lies only a few millimetres off the
		// shoulders, so the stand-in stops below them and is slimmer than the cloth's own colliders
		Place(Parts[Torso], B.HipC, B.ShC - B.Up * 0.1f * u, B.ShoulderW * 0.4f * Pw, 0.085f * u * Pd, B.Fwd);
		// The neck only has to hide the back of the collar behind it. Started at the shoulder joints it
		// reached down the chest in front of the collar (the head is well forward of the shoulders, so
		// it leans forward) and showed the user's own neckline in a bib over the garment's. It starts
		// just under the collar's rim instead: the yoke lies on the shoulders' tops beside the neck.
		const float Rim = B.Mould.bShoulders ? B.Mould.Sh[0] : 0.083f * u;
		// (an open neckline shows the chest inside it, which nothing else stands in for: there it
		// still starts at the shoulder joints)
		const bool bOpenNeck = Garment && Garment->Spec.Neck == ENeckline::VNeck;
		const V3 NeckA = B.ShC + B.Up * (bOpenNeck ? 0.f : FMath::Max(Rim - 0.035f * u, 0.03f * u)) + (Garment ? Garment->NeckLean * 0.5f : V3::ZeroVector), HeadB = B.HeadC - B.Up * 0.05f * u;
		// The head is forward of the shoulders, so led straight to it the neck came out through the front
		// of the collar and hid it. Its upper end is moved back along its line of sight instead, to the
		// shoulders' distance: on screen it stays on the user's neck.
		const V3 Sight = Normalized(HeadB - B.CamPos);
		const V3 NeckB = HeadB + Sight * FMath::Clamp(Dot(B.ShC - HeadB, Sight), 0.f, 0.35f * u);
		Place(Parts[Neck], NeckA, NeckB, 0.045f * u, 0.045f * u, B.Fwd);
		// A neck is wider than that stand-in and rarely straight above the shoulders' centre, and a
		// collar's opening is wider still: beside the stand-in the inside of the collar's back showed
		// as a dark, ragged shape against the neck. With a person mask a wider shell is drawn over
		// it, trimmed to the mask, so the user's own neck fills the collar as far as it really reaches.
		if (bMasked) Place(Parts[NeckShell], NeckA, NeckB, 0.064f * u, 0.05f * u, B.Fwd); else Parts[NeckShell].Scale = V3::ZeroVector;
		// The shoulder slopes (trapezius) between the neck and each shoulder joint. Without them the
		// inside of the garment's back shows through the collar beside the neck, where the body is.
		// They lie just under the yoke: under the shoulders' measured tops when the depth camera has
		// them (the yoke is fitted to those, see FitGarmentAsset), else under the authored slope.
		for (int s = 0; s < 2; s++)
		{
			const V3 Tip = J[s == 0 ? LM::LShoulder : LM::RShoulder] - B.ShC;
			const float r = 0.03f * u, Below = 0.024f * u + r;      // the cloth may sag 12 mm below its cut
			const float hNeck = B.Mould.bShoulders ? B.Mould.Sh[0] : 0.083f * u, hTip = B.Mould.bShoulders ? B.Mould.Sh[FBodyMould::ShN - 1] : 0.045f * u;
			if (Garment) Place(Parts[Traps + s], B.ShC + Tip * 0.4f + B.Up * (hNeck - Below), B.ShC + Tip * 0.85f + B.Up * (hTip - Below), r, r, B.Fwd);
			else Parts[Traps + s].Scale = V3::ZeroVector;
		}
		// (no wider than the measured hips, or on a slender build the thighs would stand out through
		// a hem cut to those hips)
		float HipA, HipD;
		FRestSkeleton::BodyModel(0.f, B.HipW, B.ShoulderW, u, HipA, HipD);
		const float LegMax = FMath::Max(HipA * FMath::Min(B.Profile[0], B.Profile[1]) - B.HipW * 0.5f, 0.04f * u);
		for (int i = 0; i < 4; i++)
		{
			const float r = FMath::Min(LegSegs[i].r * u, LegMax);
			// The tracked depth of a single hip joint is off by several centimetres at times, most of all
			// from behind, and then the round top of the thigh came through the garment as a disc. The
			// thighs start on the hip line instead, at the depth the garment itself is hung from.
			V3 Top = J[LegSegs[i].a];
			if (i < 2) Top -= B.PFwd * Dot(Top - B.HipC, B.PFwd);
			Place(Parts[Legs + i], Top, J[LegSegs[i].b], r, r, B.Fwd);
		}

		for (int s = 0; s < 2; s++)
		{
			const bool bLeft = s == 0;
			const int Si = bLeft ? LM::LShoulder : LM::RShoulder, Ei = bLeft ? LM::LElbow : LM::RElbow, Wi = bLeft ? LM::LWrist : LM::RWrist;
			const int Ii = bLeft ? LM::LIndex : LM::RIndex, Pi = bLeft ? LM::LPinky : LM::RPinky, Ti = bLeft ? LM::LThumb : LM::RThumb;
			const V3 S = J[Si], E = J[Ei], W = J[Wi];
			const float L1 = V3::Distance(S, E), L2 = V3::Distance(E, W);
			const float RUpper = 0.039f * u, RFore = 0.033f * u, m = ArmMargin * g;

			// arm: covered from the shoulder to the cuff, bare (oversized + trimmed) after it
			const float Cuff = Clamp01(Sleeve) * (L1 + L2);
			const float Bare = Cuff + (Cuff > 0.f ? 0.02f * u + RFore + m : 0.06f * u);   // clear of the cuff / armhole
			auto P = [&](float x) { return x <= L1 ? LerpV(S, E, x / FMath::Max(L1, 1e-4f)) : LerpV(E, W, (x - L1) / FMath::Max(L2, 1e-4f)); };

			// under a sleeve the stand-in is slimmer still: the sleeve head is sewn close to the arm
			const float RCu = 0.85f * RUpper, RCf = 0.85f * RFore;
			if (Cuff > 0.f) Place(Parts[Covered + 2 * s], S, P(FMath::Min(Cuff, L1)), RCu, RCu, B.Fwd); else Parts[Covered + 2 * s].Scale = V3::ZeroVector;
			if (Cuff > L1) Place(Parts[Covered + 2 * s + 1], E, P(Cuff), RCf, RCf, B.Fwd); else Parts[Covered + 2 * s + 1].Scale = V3::ZeroVector;
			if (Cuff > 0.f) Cover.Emplace(S, P(FMath::Min(Cuff, L1)), RUpper + Room);      // the sleeve
			if (Cuff > L1) Cover.Emplace(E, P(Cuff), RFore + Room);

			const int X0 = Exposed + 2 * s, X1 = X0 + 1;
			if (Bare < L1)
			{
				PlaceExposed(X0, P(Bare), E, RUpper, RUpper, B.Fwd, m, bMasked);
				PlaceExposed(X1, E, W, RFore, RFore, B.Fwd, m, bMasked);
			}
			else if (Bare < L1 + L2)
			{
				PlaceExposed(X0, P(Bare), W, RFore, RFore, B.Fwd, m, bMasked);
				HideExposed(X1);
			}
			else { HideExposed(X0); HideExposed(X1); }
			Props(X0, bMasked, m, Offset(MaskJoints, J, Ei, Wi));
			Props(X1, bMasked, m, Offset(MaskJoints, J, Ei, Wi));

			// hand: wrist -> past the knuckles to cover the fingers; thumb separately
			const V3 K = (J[Ii] + J[Pi]) * 0.5f;
			V3 Dir = K - W;
			const float Dl = Dir.Size();
			Dir = Dl > 1e-4f ? Dir / Dl : B.Up;
			const float RHand = FMath::Clamp(V3::Distance(J[Ii], J[Pi]) * 0.6f, 0.03f * u, 0.05f * u);
			// (told from the clothes by its colour, a hand needs less room, and more would take in the other, bare arm)
			const float Mh = (bParts ? 0.4f : 1.f) * HandMargin * g;
			const V3 H0 = W + Dir * (Sleeve > 0.9f ? RHand + Mh : 0.f);              // long sleeves: clear of the cuff
			// Pointed at the camera, a hand is seen end on, where it is as deep as it is wide.
			const V3 Look = Normalized(W - B.CamPos);
			const float EndOn = Ramp(0.6f, 0.9f, FMath::Abs(Dot(Dir, Look)));
			const float RDeep = Lerp(0.6f, 1.f, EndOn) * RHand;
			PlaceExposed(Hands + s, H0, K + Dir * 0.07f * u, RHand, RDeep, Cross(Dir, B.Right), Mh, bMasked);
			Props(Hands + s, bMasked, Mh, Offset(MaskJoints, J, Wi, Ii));
			const V3 T = J[Ti];
			const V3 Td = (T - W).SizeSquared() > 1e-6f ? Normalized(T - W) : Dir;
			PlaceExposed(Thumbs + s, W + Td * 0.02f * u, T + Td * 0.035f * u, 0.018f * u, 0.018f * u, B.Fwd, Mh * 0.6f, bMasked);
			Props(Thumbs + s, bMasked, Mh * 0.6f, Offset(MaskJoints, J, Wi, Ti));
		}

		// ---- head, with room for hair
		const float Mhd = HeadMargin * g;
		const V3 HeadSize(B.HeadR * 1.9f, B.HeadR * 2.3f, B.HeadR * 2.1f);
		const FFrame Hf = FFrame::Look(B.HeadC + B.Up * 0.02f * u, B.Fwd, B.Up);
		Parts[Head].F = Parts[Core(Head)].F = Hf;
		Parts[Core(Head)].Scale = HeadSize;
		// The shell has room for hair above and beside the head, not below the chin: there the person
		// mask holds the neck and chest too and trims nothing, so it cut the front out of every collar.
		Parts[Head].F.o += Hf.y * (0.5f * Mhd);
		Parts[Head].Scale = bMasked ? HeadSize + V3(2.f * Mhd, Mhd, 2.f * Mhd) : V3::ZeroVector;
		Props(Head, bMasked, Mhd, Offset(MaskJoints, J, LM::LEar, LM::REar));
		for (int i = 0; i < Exposed; i++) Props(i, false, 0.f, V3::ZeroVector);
		for (int i = Cores; i < Total; i++) Props(i, false, 0.f, V3::ZeroVector);
		// Both neck parts are drawn 2 cm further from the viewer than they are: the neck leans with the
		// head, so on one side it cut through the collar that lies against it and left a notch in its
		// rim. Set back, the collar's near side wins; the back of the collar, a neck's depth behind,
		// stays hidden.
		Props(Neck, false, 0.02f * u, V3::ZeroVector);
		// The torso and the thighs are drawn 4 cm further away too. They only have to hide the far side
		// of the garment, and where the garment is cut closer than they are thick (a hip measured
		// shallow by a camera looking down at the user) they came through its front: on the mirror,
		// where the stand-ins are black, a hole in the garment.
		Props(Torso, false, SetBack * u, V3::ZeroVector);
		// (the thighs, as thick as the garment's back is far from the hip joints, further still)
		for (int i = 0; i < 2; i++) Props(Legs + i, false, 0.07f * u, V3::ZeroVector);
		// So are the arms inside a sleeve and the shoulder slopes under the yoke, by about their own
		// thickness. The far side of a sleeve is a sleeve's width behind its near side, so they still
		// hide it; but the cloth trails a fast arm, and bunches where an arm is pressed to the body,
		// and they came through it there: the user's own sleeve in a hole in the garment's.
		for (int i = 0; i < 4; i++) Props(Covered + i, false, SetBack * u, V3::ZeroVector);
		for (int s = 0; s < 2; s++) Props(Traps + s, false, 0.03f * u, V3::ZeroVector);
		Props(NeckShell, bMasked, 0.035f * u, Offset(MaskJoints, J, LM::LShoulder, LM::RShoulder));
		for (int i = 0; i < Total; i++) Parts[i].Class = Parts[i].PushStart = 0.f;
		// The mask tells skin from the clothes the user came in: then every part is trimmed to the
		// pixels it stands for, over the garment too. A hand is drawn finger by finger, with none of
		// the shirt behind it, and nothing drawn beside the neck or in a cuff is the user's own shirt.
		if (bMasked && bParts)
		{
			const V3 Body = (Offset(MaskJoints, J, LM::LShoulder, LM::RShoulder) + Offset(MaskJoints, J, LM::LHip, LM::RHip)) * 0.5f;
			for (int i = 0; i < Total; i++)
			{
				if (i >= Core(Exposed) && i <= Core(Head)) { Parts[i].Scale = V3::ZeroVector; continue; }   // the shells do it all
				FPart& P = Parts[i];
				if (!P.bTrim) { P.bTrim = true; P.Offset = i >= Covered && i < Exposed ? Offset(MaskJoints, J, i < Covered + 2 ? LM::LElbow : LM::RElbow, i < Covered + 2 ? LM::LWrist : LM::RWrist) : Body; }
				// (a long sleeve covers the arm a hand is laid on, so there the hand is drawn without it; nor
				// is the throat behind a raised thumb the thumb's)
				P.Class = i >= Hands && i < Head ? NotAnArm : i >= Exposed && i < Head ? NotClothesNorHair : NotClothes;
			}
			// a face looks out over a collar, never from behind it (a chin held low sank into a stand collar);
			// but from behind the collar is in front of the nape, and stood cut off at the shoulders there
			const float Facing = Dot(B.Fwd, Normalized(B.CamPos - B.ShC)), Behind = Ramp(0.f, 0.5f, -Facing);
			Parts[Head].Push = (0.05f * Behind - 0.05f * Ramp(-0.1f, 0.5f, Facing)) * u;
			// (a collar leaning with the neck leans away from a viewer behind it, into the neck)
			Parts[Neck].Push += 0.03f * u * Behind;
			Parts[NeckShell].Push += 0.035f * u * Behind;
			// An open neckline shows what is really in it, the user's own collar included: trimmed to
			// skin there, the inside of the garment's back filled the V up to the throat.
			if (bOpenNeck) Parts[Neck].Class = Parts[NeckShell].Class = 0.52f;
			for (int s = 0; s < 2; s++)
			{
				// what the camera sees of a hand has nothing in front of it
				Parts[Hands + s].Push = Parts[Thumbs + s].Push = (Sleeve > 0.9f ? -0.08f : -0.12f) * u;
				// (but hanging down it comes out of its cuff: the wrist's end stood on the front of it)
				if (Sleeve > 0.9f) Parts[Hands + s].PushStart = 0.08f * u * Ramp(0.7f, 0.9f, -Dot(Normalized(J[s == 0 ? LM::LIndex : LM::RIndex] - J[s == 0 ? LM::LWrist : LM::RWrist]), B.Up));
				// nor of a bare arm: held against the body, a forearm sank into the front of the garment
				Parts[Exposed + 2 * s].Push = Parts[Exposed + 2 * s + 1].Push = -0.12f * u;
				// (but it comes out of its sleeve: with the elbow bent the shell reached back over the cuff
				// and bit pieces out of its edge)
				Parts[Exposed + 2 * s].PushStart = 0.14f * u;
			}
		}
		if (Cover.Num() > MaxCover) Cover.SetNum(MaxCover);
		for (int i = 0; DevHide && i < Total; i++) if (DevHide & (1u << i)) Parts[i].Scale = V3::ZeroVector;
		Emit();
	}

	void FBodyProxy::Emit()
	{
		int Base = 0;
		for (int i = 0; i < Total; i++)
		{
			const FPart& P = Parts[i];
			const TArray<V3>& Vs = P.bSphere ? SphereV : CapsuleV;
			const TArray<V3>& Ns = P.bSphere ? SphereN : CapsuleN;
			const bool bHidden = P.Scale.IsNearlyZero();
			const V2 A1(P.Offset.X, P.Offset.Y), A2(P.Offset.Z, P.Push), A3(P.bTrim ? 1.f : 0.f, P.Class);
			for (int k = 0; k < Vs.Num(); k++)
			{
				const int Vi = Base + k;
				if (bHidden) { Mesh.Pos[Vi] = P.F.o; Mesh.Nrm[Vi] = VUp; }
				else
				{
					const V3 l = Vs[k] * P.Scale;
					Mesh.Pos[Vi] = P.F.ToWorld(l);
					const V3 n = Ns[k];
					Mesh.Nrm[Vi] = Normalized(P.F.Dir(V3(n.X / FMath::Max(P.Scale.X, 1e-5f), n.Y / FMath::Max(P.Scale.Y, 1e-5f), n.Z / FMath::Max(P.Scale.Z, 1e-5f))));
				}
				Mesh.Tan[Vi] = V4(P.F.x.X, P.F.x.Y, P.F.x.Z, 1.f);
				UV1[Vi] = A1; UV2[Vi] = V2(A2.X, A2.Y + (Vs[k].Y < 0.f ? P.PushStart : 0.f)); UV3[Vi] = A3;
			}
			Base += Vs.Num();
		}
	}
}
