#include "ReflectARMirror.h"
#include "ProceduralMeshComponent.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/PostProcessComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture2D.h"
#include "Engine/World.h"
#include "Engine/Engine.h"
#include "EngineUtils.h"
#include "GameFramework/PlayerController.h"
#include "Kismet/KismetSystemLibrary.h"
#include "Materials/MaterialInterface.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialParameterCollection.h"
#include "Materials/MaterialParameterCollectionInstance.h"
#include "Framework/Application/SlateApplication.h"
#include "Rendering/SlateRenderer.h"
#include "RenderingThread.h"
#include "HAL/PlatformFileManager.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "UnrealClient.h"

using namespace ReflectAR;

static const TCHAR* MatDir = TEXT("/Game/ReflectAR/");
static constexpr float RibTile = 0.16f;          // m per repeat of the rib texture (24 ribs of 2 x 2 stitches)
static constexpr int RibSectionIndex = FGarmentTrims::NumSections;

AReflectARMirror::AReflectARMirror()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickGroup = TG_PostPhysics;
	RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
	MirrorWorld = CreateDefaultSubobject<USceneComponent>(TEXT("MirrorWorld"));
	MirrorWorld->SetupAttachment(RootComponent);
	ProxyMesh = CreateDefaultSubobject<UProceduralMeshComponent>(TEXT("BodyProxy"));
	ProxyMesh->SetupAttachment(MirrorWorld);
	FeedQuad = CreateDefaultSubobject<UProceduralMeshComponent>(TEXT("CameraFeed"));
	FeedQuad->SetupAttachment(MirrorWorld);
	Cube = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("CubeTest"));
	Cube->SetupAttachment(MirrorWorld);
	KeyLight = CreateDefaultSubobject<UDirectionalLightComponent>(TEXT("KeyLight"));
	KeyLight->SetupAttachment(RootComponent);
	KeyLight->ForwardShadingPriority = 1;   // the key, not the fill, is the main light for translucency (set before the proxy exists)
	BounceLight = CreateDefaultSubobject<UDirectionalLightComponent>(TEXT("BounceLight"));
	BounceLight->SetupAttachment(RootComponent);
	FillLight = CreateDefaultSubobject<UDirectionalLightComponent>(TEXT("FillLight"));
	FillLight->SetupAttachment(RootComponent);
	PostProcess = CreateDefaultSubobject<UPostProcessComponent>(TEXT("Look"));
	PostProcess->SetupAttachment(RootComponent);
	for (V3& j : MaskJoints) j = V3::ZeroVector;
}

AReflectARMirror* AReflectARMirror::Get(const UWorld* World)
{
	if (!World) return nullptr;
	if (TActorIterator<AReflectARMirror> It(const_cast<UWorld*>(World)); It) return *It;
	return nullptr;
}

UMaterialInterface* AReflectARMirror::LoadMat(const TCHAR* Name) const
{
	const FString Path = FString(MatDir) + Name + TEXT(".") + Name;
	UMaterialInterface* M = LoadObject<UMaterialInterface>(nullptr, *Path);
	if (!M)
	{
		UE_LOG(LogTemp, Error, TEXT("ReflectAR: %s is missing. Run Content/Python/reflectar_setup.py in the editor (Tools > Execute Python Script)."), *Path);
		M = LoadObject<UMaterialInterface>(nullptr, TEXT("/Engine/EngineMaterials/DefaultMaterial.DefaultMaterial"));
	}
	return M;
}

// ======================================================================== setup
void AReflectARMirror::BeginPlay()
{
	Super::BeginPlay();
	// -ReflectARMirrorOutput: this process is the picture for the two-way mirror. The garments alone
	// on black, seen from the user's eye, with no interface and no camera image (which perception
	// doesn't send on this port). It runs beside the view on the camera image, off the same camera.
	bMirrorOutput = FParse::Param(FCommandLine::Get(), TEXT("ReflectARMirrorOutput"));
	int32 Port = bMirrorOutput ? 5567 : 5566;
	FParse::Value(FCommandLine::Get(), TEXT("ReflectARPort="), Port);
	if (bMirrorOutput) Mode = EMirrorViewMode::Mirror;
	Tracking = MakeUnique<FTrackingClient>(TEXT("127.0.0.1"), Port);
	// start the mirror calibration from values found earlier and not yet in perception's config
	{ float V = 0.f; if (FParse::Value(FCommandLine::Get(), TEXT("ReflectARTiltAdj="), V)) Tracking->TiltAdjust = V; }
	{ float V = 0.f; if (FParse::Value(FCommandLine::Get(), TEXT("ReflectARXAdj="), V)) Tracking->XAdjust = V; }
	FParse::Value(FCommandLine::Get(), TEXT("ReflectARScaleAdj="), ScaleAdjust);
	Params = LoadObject<UMaterialParameterCollection>(nullptr, TEXT("/Game/ReflectAR/MPC_ReflectAR.MPC_ReflectAR"));

	MirrorWorld->SetRelativeTransform(FTransform(BodyBasis(), FVector::ZeroVector, FVector(100.0)));

	// ---- look: physical units, a fixed camera exposure, no tone curve (the camera feed passes
	// through unchanged), no bloom / vignette / blur, so black stays black on the mirror
	FPostProcessSettings& S = PostProcess->Settings;
	PostProcess->bUnbound = true;
	S.bOverride_AutoExposureMethod = true; S.AutoExposureMethod = AEM_Manual;
	S.bOverride_AutoExposureApplyPhysicalCameraExposure = true; S.AutoExposureApplyPhysicalCameraExposure = 1;
	S.bOverride_CameraISO = true; S.CameraISO = 100.f;
	S.bOverride_CameraShutterSpeed = true; S.CameraShutterSpeed = 60.f;
	S.bOverride_DepthOfFieldFstop = true; S.DepthOfFieldFstop = 4.f;        // EV100 = log2(4^2 * 60) ~ 9.9
	S.bOverride_AutoExposureBias = true; S.AutoExposureBias = 0.f;
	S.bOverride_ToneCurveAmount = true; S.ToneCurveAmount = 0.f;
	S.bOverride_ExpandGamut = true; S.ExpandGamut = 0.f;
	S.bOverride_BlueCorrection = true; S.BlueCorrection = 0.f;
	S.bOverride_BloomIntensity = true; S.BloomIntensity = 0.f;
	S.bOverride_VignetteIntensity = true; S.VignetteIntensity = 0.f;
	S.bOverride_MotionBlurAmount = true; S.MotionBlurAmount = 0.f;
	S.bOverride_SceneFringeIntensity = true; S.SceneFringeIntensity = 0.f;
	S.bOverride_FilmGrainIntensity = true; S.FilmGrainIntensity = 0.f;
	S.bOverride_LensFlareIntensity = true; S.LensFlareIntensity = 0.f;

	// key with soft shadows and contact shadows, plus a dim fill so shadowed folds aren't black
	for (UDirectionalLightComponent* L : { KeyLight, BounceLight, FillLight })
	{
		L->SetMobility(EComponentMobility::Movable);
		L->bAtmosphereSunLight = false;
	}
	KeyLight->SetIntensity(KeyLux * ShadowShare);
	BounceLight->SetIntensity(KeyLux * (1.f - ShadowShare));
	BounceLight->SetCastShadows(false);
	// A room lit from everywhere: under his own arms the user's shirt darkens by less than a tenth, with no
	// edge to it. An outlined shadow of each hand slid over the garment with the arms and looked like the
	// cloth itself moving.
	KeyLight->SetLightSourceAngle(30.f);
	// A room bounces light into shadows: black ones under an arm read as holes, and with the arms held
	// forward, as a stripe down the belly. The light's own ShadowAmount does nothing with virtual
	// shadow maps, so most of the light comes from BounceLight, the same but without shadows.
	KeyLight->SetCastShadows(true);
	KeyLight->ContactShadowLength = 0.03f;
	FillLight->SetIntensity(FillLux);
	FillLight->SetCastShadows(false);

	// ---- proxies, feed, cube
	ProxyMat = UMaterialInstanceDynamic::Create(LoadMat(TEXT("M_Proxy")), this);
	FeedMat = UMaterialInstanceDynamic::Create(LoadMat(TEXT("M_Feed")), this);
	ProxyMesh->SetMaterial(0, ProxyMat);
	// The stand-ins for the body cast no shadows on the garment. The head's fell across one shoulder
	// beside the neck and read as a dark hole in the collar, and an arm's as a blot on the belly:
	// where the room's light really comes from isn't known, and a wrong shadow is worse than none.
	// (The garment still shadows itself: a sleeve on the body, the collar on the yoke.)
	ProxyMesh->SetCastShadow(false);
	FeedQuad->SetMaterial(0, FeedMat);
	FeedQuad->SetCastShadow(false);
	if (UStaticMesh* CubeMesh = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube")))
	{
		Cube->SetStaticMesh(CubeMesh);
		UMaterialInstanceDynamic* M = UMaterialInstanceDynamic::Create(LoadMat(TEXT("M_Trim")), this);
		M->SetVectorParameterValue(TEXT("Tint"), FLinearColor(0.6f, 0.6f, 0.6f));
		M->SetScalarParameterValue(TEXT("Roughness"), 0.5f);
		Cube->SetMaterial(0, M);
		Keep.Add(M);
		Cube->SetRelativeScale3D(FVector(0.002));       // 0.2 m: the static cube is 100 units, MirrorWorld scales by 100
	}
	Cube->SetVisibility(false);
	CreateGarments();
}

void AReflectARMirror::EndPlay(const EEndPlayReason::Type Reason)
{
	SetLatencyTest(false);
	Tracking.Reset();
	Super::EndPlay(Reason);
}

void AReflectARMirror::CreateGarments()
{
	const TArray<FGarmentSpec>& Specs = GarmentCatalog();
	UMaterialInterface* Fabric = LoadMat(TEXT("M_Fabric")), *FabricFade = LoadMat(TEXT("M_FabricFade"));
	UMaterialInterface* Trim = LoadMat(TEXT("M_Trim")), *TrimFade = LoadMat(TEXT("M_TrimFade"));
	for (int i = 0; i < Specs.Num(); i++)
	{
		const FGarmentSpec& Sp = Specs[i];
		FGarmentSlot& G = Garments.AddDefaulted_GetRef();
		G.Sim = MakeUnique<FClothGarment>(Sp, Rig);
		G.Mesh = NewObject<UProceduralMeshComponent>(this, *FString::Printf(TEXT("Garment_%d"), i));
		G.Trims = NewObject<UProceduralMeshComponent>(this, *FString::Printf(TEXT("Trims_%d"), i));
		for (UProceduralMeshComponent* C : { G.Mesh, G.Trims })
		{
			C->SetupAttachment(MirrorWorld);
			C->RegisterComponent();
			C->SetCastShadow(true);                     // the garment shadows itself (sleeves on the torso)
			C->bUseAsyncCooking = true;
			C->SetVisibility(false);
		}
		const FFabricMaps& Maps = FFabricMaps::Get(Sp);
		for (int f = 0; f < 2; f++)
		{
			UMaterialInstanceDynamic** Set = f == 0 ? G.Opaque : G.Fade;
			Set[0] = UMaterialInstanceDynamic::Create(f == 0 ? Fabric : FabricFade, this);
			Set[0]->SetTextureParameterValue(TEXT("BaseColorMap"), Maps.BaseColor.Get());
			Set[0]->SetTextureParameterValue(TEXT("NormalMap"), Maps.Normal.Get());
			Set[0]->SetTextureParameterValue(TEXT("MaskMap"), Maps.Mask.Get());
			Set[0]->SetScalarParameterValue(TEXT("Tile"), 1.f / FMath::Max(Sp.Tile, 0.01f));   // UVs are metres of fabric
			Set[0]->SetScalarParameterValue(TEXT("Sheen"), Sp.Sheen);
			Set[0]->SetScalarParameterValue(TEXT("Cloth"), Sp.Cloth);
			Set[0]->SetTextureParameterValue(TEXT("FoldMap"), FFabricMaps::Fold());
			Set[0]->SetScalarParameterValue(TEXT("FoldTile"), 1.f / FoldTileM);
			Set[0]->SetScalarParameterValue(TEXT("Fold"), Sp.Fold * FoldGain);
			for (int k = 1; k < 3; k++)
			{
				Set[k] = UMaterialInstanceDynamic::Create(f == 0 ? Trim : TrimFade, this);
				Set[k]->SetVectorParameterValue(TEXT("Tint"), k == 1 ? Sp.Trim : Sp.Metal);
				Set[k]->SetScalarParameterValue(TEXT("Metallic"), k == 1 ? 0.f : 1.f);
				Set[k]->SetScalarParameterValue(TEXT("Roughness"), k == 1 ? 0.45f : 0.25f);
			}
			const FFabricMaps& Rib = FFabricMaps::GetRib(Sp);
			Set[3] = UMaterialInstanceDynamic::Create(f == 0 ? Fabric : FabricFade, this);
			Set[3]->SetTextureParameterValue(TEXT("BaseColorMap"), Rib.BaseColor.Get());
			Set[3]->SetTextureParameterValue(TEXT("NormalMap"), Rib.Normal.Get());
			Set[3]->SetTextureParameterValue(TEXT("MaskMap"), Rib.Mask.Get());
			Set[3]->SetScalarParameterValue(TEXT("Tile"), 1.f / RibTile);
			Set[3]->SetScalarParameterValue(TEXT("Sheen"), 0.2f);
			Set[3]->SetTextureParameterValue(TEXT("FoldMap"), FFabricMaps::Fold());
			Set[3]->SetScalarParameterValue(TEXT("FoldTile"), 1.f / FoldTileM);
			Set[3]->SetScalarParameterValue(TEXT("Fold"), 0.f);          // a band is stretched flat
			for (int k = 0; k < 4; k++) Keep.Add(Set[k]);
		}
	}
}

// ======================================================================== input
void AReflectARMirror::HandleInput()
{
	APlayerController* PC = GetWorld()->GetFirstPlayerController();
	if (PC)
	{
		auto Pressed = [PC](const FKey& K) { return PC->WasInputKeyJustPressed(K); };
		if (bMirrorOutput)
		{
			// Calibration at the mirror, by eye against the reflection. The arrows move the clothes: up /
			// down by changing the camera's downward tilt (0.25 degrees a press), left / right by moving
			// the camera sideways (5 mm a press). U / D make the picture larger / smaller about the chest
			// (0.5 % a press). Shift: four times the step. The totals are logged, and go into
			// perception/calib/config.json (camera_pose.tilt_down_deg, pos_m[0], screen.picture_scale).
			// The garments change with , and . here (and with swipes).
			const float Big = PC->IsInputKeyDown(EKeys::LeftShift) || PC->IsInputKeyDown(EKeys::RightShift) ? 4.f : 1.f;
			const float dT = (Pressed(EKeys::Down) ? 0.25f : 0.f) - (Pressed(EKeys::Up) ? 0.25f : 0.f);
			const float dX = (Pressed(EKeys::Right) ? 0.005f : 0.f) - (Pressed(EKeys::Left) ? 0.005f : 0.f);
			const float dS = (Pressed(EKeys::U) ? 0.005f : 0.f) - (Pressed(EKeys::D) ? 0.005f : 0.f);
			if (dT != 0.f || dX != 0.f || dS != 0.f)
			{
				const float Ta = Tracking->TiltAdjust.load(), Xa = Tracking->XAdjust.load();
				Tracking->TiltAdjust = Ta + dT * Big;
				Tracking->XAdjust = Xa + dX * Big;
				ScaleAdjust *= 1.f + dS * Big;
				const TSharedPtr<FTrackingFrame> Fr = Tracking->Latest;
				const float Tilt0 = Fr.IsValid() ? Fr->Cam.tilt - Ta : 0.f, X0 = Fr.IsValid() ? Fr->Cam.PosMirror.X - Xa : 0.f, S0 = Fr.IsValid() ? Fr->Screen.Scale : 1.f;
				CalibText = FString::Printf(TEXT("tilt_down_deg %.2f   pos x %.3f m   picture_scale %.3f"), Tilt0 + Ta + dT * Big, X0 + Xa + dX * Big, S0 * ScaleAdjust);
				CalibTime = FTrackingClient::Now();
				UE_LOG(LogTemp, Log, TEXT("[ReflectAR calib] %s"), *CalibText);
			}
			if (Pressed(EKeys::Period)) Browse(+1);
			if (Pressed(EKeys::Comma)) Browse(-1);
		}
		else
		{
			if (Pressed(EKeys::Right)) Browse(+1);
			if (Pressed(EKeys::Left)) Browse(-1);
			if (Pressed(EKeys::D)) bShowDebug = !bShowDebug;
		}
		if (Pressed(EKeys::SpaceBar)) Select();
		if (Pressed(EKeys::M) && !bMirrorOutput) Mode = Mode == EMirrorViewMode::CameraFeed ? EMirrorViewMode::Mirror : EMirrorViewMode::CameraFeed;
		if (Pressed(EKeys::B)) bShowProxy = !bShowProxy;
		if (Pressed(EKeys::C)) bCubeTest = !bCubeTest;
		if (Pressed(EKeys::P)) { bPredict = !bPredict; Toast(bPredict ? TEXT("Prediction on") : TEXT("Prediction off")); }
		if (Pressed(EKeys::O)) { bTrimToMask = !bTrimToMask; Toast(bTrimToMask ? TEXT("Occlusion: person mask") : TEXT("Occlusion: capsules only")); }
		if (Pressed(EKeys::L)) SetLatencyTest(!bLatencyTest);
		if (Pressed(EKeys::K)) { Rig.bStabilise = !Rig.bStabilise; Toast(Rig.bStabilise ? TEXT("Skeleton stabilisation on") : TEXT("Skeleton stabilisation off")); }
		if (Pressed(EKeys::LeftBracket)) LeadMs -= 5.f;
		if (Pressed(EKeys::RightBracket)) LeadMs += 5.f;
		if (Pressed(EKeys::Escape)) UKismetSystemLibrary::QuitGame(this, PC, EQuitPreference::Quit, false);
	}
	FString E;
	while (Tracking->Events.Dequeue(E))
	{
		if (E == TEXT("next")) Browse(+1);
		else if (E == TEXT("prev")) Browse(-1);
		else if (E == TEXT("select")) Select();
	}
}

void AReflectARMirror::Browse(int D)
{
	Garments[Current].Mesh->SetVisibility(false);
	Garments[Current].Trims->SetVisibility(false);
	Current = (Current + D + Garments.Num()) % Garments.Num();
	LastBrowseDir = D;
	LastBrowseTime = FTrackingClient::Now();
}

void AReflectARMirror::Select()
{
	Selected = Current;
	Toast(FString::Printf(TEXT("Selected: %s"), *GarmentCatalog()[Current].Name));
}

UTexture2D* AReflectARMirror::Swatch(int32 I) const
{
	return FFabricMaps::Get(GarmentCatalog()[I]).BaseColor.Get();
}

// ======================================================================== unattended checks
// -ReflectARShots=<seconds> saves a screenshot (UI included) to Saved/Screenshots at that interval,
// -ReflectARCycle=<seconds> steps through the garments, -ReflectARMirrorMode starts in Mirror mode
// (-ReflectARMirrorOutput, read in BeginPlay, is the mirror's own process: see run_mirror_output.sh),
// -ReflectARNoStab starts with the skeleton's depth stabilisation off, -ReflectARNoMask with the
// occluders not trimmed to the person mask, -ReflectARNoProxy without the occluders at all,
// -ReflectARHide=<bits> without occluder part i for each set bit i (FBodyProxy's enum),
// -ReflectARProxy shows the body stand-ins.
void AReflectARMirror::DevTick(double NowT)
{
	if (DevShotEvery < 0.f)
	{
		DevShotEvery = DevCycleEvery = 0.f;
		FParse::Value(FCommandLine::Get(), TEXT("ReflectARShots="), DevShotEvery);
		FParse::Value(FCommandLine::Get(), TEXT("ReflectARCycle="), DevCycleEvery);
		if (FParse::Param(FCommandLine::Get(), TEXT("ReflectARMirrorMode"))) Mode = EMirrorViewMode::Mirror;
		if (FParse::Param(FCommandLine::Get(), TEXT("ReflectARProxy"))) bShowProxy = true;
		if (FParse::Param(FCommandLine::Get(), TEXT("ReflectARNoStab"))) Rig.bStabilise = false;
		if (FParse::Param(FCommandLine::Get(), TEXT("ReflectARNoShadow"))) KeyLight->SetCastShadows(false);
		if (FParse::Param(FCommandLine::Get(), TEXT("ReflectARProxyShadow"))) ProxyMesh->SetCastShadow(true);
		{ int32 Hide = 0; if (FParse::Value(FCommandLine::Get(), TEXT("ReflectARHide="), Hide)) Proxy.DevHide = uint32(Hide); }   // bit i hides occluder part i
		if (FParse::Param(FCommandLine::Get(), TEXT("ReflectARNoMask"))) bTrimToMask = false;
		DevNextShot = NowT + DevShotEvery; DevNextCycle = NowT + DevCycleEvery;
	}
	if (DevCycleEvery > 0.f && NowT >= DevNextCycle) { Browse(+1); DevNextCycle = NowT + DevCycleEvery; }
	if (DevShotEvery > 0.f && NowT >= DevNextShot)
	{
		// (the name carries how far the user is turned, so shots of a turn can be picked out)
		const FString Name = FString::Printf(TEXT("%s/shot_%03d_%s_yaw%+04d.png"), *(FPaths::ProjectSavedDir() / TEXT("Screenshots")), DevShots++,
			*GarmentCatalog()[Current].Name.Replace(TEXT(" "), TEXT("")), bTracked ? FMath::RoundToInt(Rig.YawDeg) : 0);
		FScreenshotRequest::RequestScreenshot(Name, true, false);
		DevNextShot = NowT + DevShotEvery;
	}
}

// ======================================================================== latency test
/** Rows written from the render thread when a frame is presented; times on the local clock (s). */
struct AReflectARMirror::FLatencyLog
{
	FCriticalSection Lock;
	TUniquePtr<IFileHandle> File;
	int32 RenderSeq = -1, LoggedSeq = -1;           // render thread only
	double Arrive = 0, Poll = 0, Tick = 0, Offset = 0;

	void Write(const FString& Line)
	{
		const FTCHARToUTF8 U(*Line);
		FScopeLock L(&Lock);
		if (File) File->Write(reinterpret_cast<const uint8*>(U.Get()), U.Length());
	}
};

void AReflectARMirror::SetLatencyTest(bool bOn)
{
	if (bOn == bLatencyTest && (bOn == LatLog.IsValid())) return;
	bLatencyTest = bOn;
	if (bOn)
	{
		const FString Dir = FPaths::ProjectSavedDir() / TEXT("ReflectAR");
		IPlatformFile& PF = FPlatformFileManager::Get().GetPlatformFile();
		PF.CreateDirectoryTree(*Dir);
		const FString Path = Dir / TEXT("latency_unreal.csv");
		LatLog = MakeShared<FLatencyLog, ESPMode::ThreadSafe>();
		LatLog->File.Reset(PF.OpenWrite(*Path));
		// times: local clock (s); perception clock = local - clock_offset
		LatLog->Write(TEXT("seq,t_arrive_local,t_poll_local,t_tick_local,t_present_local,clock_offset\n"));
		LatLastSeq = -1;
		bPredictBeforeTest = bPredict;
		bPredict = false;                               // measure the raw pipeline, not the prediction
		if (FSlateApplication::IsInitialized() && FSlateApplication::Get().GetRenderer())
		{
			TWeakPtr<FLatencyLog, ESPMode::ThreadSafe> Weak = LatLog;
			PresentHandle = FSlateApplication::Get().GetRenderer()->OnBackBufferReadyToPresent().AddLambda(
				[Weak](SWindow&, ISlateViewportProvider&)
				{
					TSharedPtr<FLatencyLog, ESPMode::ThreadSafe> Log = Weak.Pin();
					if (!Log || Log->RenderSeq < 0 || Log->RenderSeq == Log->LoggedSeq) return;
					Log->LoggedSeq = Log->RenderSeq;
					Log->Write(FString::Printf(TEXT("%d,%.6f,%.6f,%.6f,%.6f,%.6f\n"), Log->RenderSeq, Log->Arrive,
						Log->Poll, Log->Tick, FTrackingClient::Now(), Log->Offset));
				});
		}
		Toast(FString::Printf(TEXT("Latency test on: prediction off, logging to %s"), *Path));
		UE_LOG(LogTemp, Log, TEXT("ReflectAR latency test: logging to %s"), *Path);
	}
	else
	{
		if (PresentHandle.IsValid() && FSlateApplication::IsInitialized() && FSlateApplication::Get().GetRenderer())
			FSlateApplication::Get().GetRenderer()->OnBackBufferReadyToPresent().Remove(PresentHandle);
		PresentHandle.Reset();
		FlushRenderingCommands();                       // no present callback still holds the log
		LatLog.Reset();
		bPredict = bPredictBeforeTest;
		Toast(TEXT("Latency test off"));
	}
}

void AReflectARMirror::LatencyTick()
{
	const TSharedPtr<FTrackingFrame> F = Tracking->Latest;
	if (!LatLog || !F.IsValid() || F->Seq == LatLastSeq) return;
	LatLastSeq = F->Seq;
	// handed to the render thread in order, so the next present after it shows this frame's pose
	const int32 Seq = F->Seq;
	const double Arrive = F->Arrival, Poll = Tracking->LastFrameTime, TickT = FTrackingClient::Now();
	const double Offset = Tracking->PerceptionClockOffset();
	TSharedPtr<FLatencyLog, ESPMode::ThreadSafe> Log = LatLog;
	ENQUEUE_RENDER_COMMAND(ReflectARLatencyMark)([Log, Seq, Arrive, Poll, TickT, Offset](FRHICommandListImmediate&)
	{
		Log->RenderSeq = Seq; Log->Arrive = Arrive; Log->Poll = Poll; Log->Tick = TickT; Log->Offset = Offset;
	});
}

// ======================================================================== mesh upload
/** The arrays a section is converted into on its way to its component, which copies them: kept
 *  from frame to frame so they aren't allocated again for every section. Game thread only. */
struct FUploadScratch
{
	TArray<FVector> V, N; TArray<FVector2D> UV, U1, U2, U3; TArray<FProcMeshTangent> T;
};
static FUploadScratch GUpload;

static void ToUE(const FMeshSection& S, TArray<FVector>& V, TArray<FVector>& N, TArray<FVector2D>& UV, TArray<FProcMeshTangent>& T)
{
	const int n = S.Pos.Num();
	V.SetNumUninitialized(n, EAllowShrinking::No); N.SetNumUninitialized(n, EAllowShrinking::No);
	UV.SetNumUninitialized(n, EAllowShrinking::No); T.SetNumUninitialized(n, EAllowShrinking::No);
	for (int i = 0; i < n; i++)
	{
		V[i] = ToFV(S.Pos[i]);
		N[i] = ToFV(S.Nrm[i]);
		UV[i] = FVector2D(S.UV[i].X, S.UV[i].Y);
		T[i] = FProcMeshTangent(FVector(S.Tan[i].X, S.Tan[i].Y, S.Tan[i].Z), S.Tan[i].W < 0.f);
	}
}

static void Upload(UProceduralMeshComponent* C, int Index, const FMeshSection& S, bool bCreate)
{
	TArray<FVector>& V = GUpload.V; TArray<FVector>& N = GUpload.N; TArray<FVector2D>& UV = GUpload.UV; TArray<FProcMeshTangent>& T = GUpload.T;
	ToUE(S, V, N, UV, T);
	// vertex colours carry the cloth's shading data (FMeshSection::Col); sections without any read as white
	static const TArray<FColor> NoColors;
	const TArray<FColor>& Col = S.Col.Num() == S.Pos.Num() ? S.Col : NoColors;
	if (bCreate) C->CreateMeshSection(Index, V, S.Tris, N, UV, Col, T, false);
	else C->UpdateMeshSection(Index, V, N, UV, Col, T);
}

void AReflectARMirror::UploadGarment(FGarmentSlot& G)
{
	FClothGarment& Sim = *G.Sim;
	const bool bNew = Sim.ConsumeTopologyChanged();
	if (bNew)
	{
		G.Mesh->ClearAllMeshSections();
		G.Trims->ClearAllMeshSections();
		G.bHasTrims = Sim.Trims.IsValid() || Sim.RibSection.Tris.Num() > 0;
		G.bFading = -1;
	}
	Upload(G.Mesh, 0, Sim.BodySection, bNew);
	if (Sim.Trims.IsValid())
		for (int s = 0; s < FGarmentTrims::NumSections; s++)
			if (Sim.Trims->Sections[s].Tris.Num() > 0) Upload(G.Trims, s, Sim.Trims->Sections[s], bNew);
	if (Sim.RibSection.Tris.Num() > 0) Upload(G.Trims, RibSectionIndex, Sim.RibSection, bNew);
}

/** Opaque while fully shown (proper depth, shadows); a translucent copy while fading or dimmed. */
void AReflectARMirror::ApplyMaterials(FGarmentSlot& G, float Alpha)
{
	const bool bFade = Alpha < 0.999f;
	if (bFade)
		for (UMaterialInstanceDynamic* M : G.Fade) M->SetScalarParameterValue(TEXT("Alpha"), Alpha);
	if (G.bFading == int(bFade)) return;
	UMaterialInstanceDynamic** Set = bFade ? G.Fade : G.Opaque;
	G.Mesh->SetMaterial(0, Set[0]);
	for (int s = 0; s < 4; s++) G.Trims->SetMaterial(s, Set[s]);
	G.bFading = int(bFade);
}

// ======================================================================== frame
void AReflectARMirror::LogStats(float Dt)
{
	StatWorst = FMath::Max(StatWorst, Dt); StatSum += Dt; StatN++;
	const FClothGarment& Cg = *Garments[Current].Sim;
	StatCloth = FMath::Max(StatCloth, Cg.LastStepMs);
	RenderFps = Dt > 0 ? FMath::Lerp(RenderFps, 1.f / Dt, 0.1f) : RenderFps;
	const double NowT = FTrackingClient::Now();
	if (NowT - StatT < 3.0) return;
	int Rb = 0;
	for (const FGarmentSlot& G : Garments) Rb += G.Sim->RebuildCount;
	UE_LOG(LogTemp, Log, TEXT("[ReflectAR mould] valid %d shoulders %d: %.3f %.3f %.3f %.3f m above the joints | from perception: %d values, first %.3f"), int(Rig.Mould.bValid), int(Rig.Mould.bShoulders), Rig.Mould.Sh[0], Rig.Mould.Sh[1], Rig.Mould.Sh[2], Rig.Mould.Sh[3], Tracking->Latest.IsValid() ? Tracking->Latest->ShapeSh.Num() : -1, Tracking->Latest.IsValid() && Tracking->Latest->ShapeSh.Num() ? Tracking->Latest->ShapeSh[0] : 0.f);
	UE_LOG(LogTemp, Log, TEXT("[ReflectAR body] yaw %.1f deg, shoulders %.3f m, hips %.3f m, torso %.3f m, shoulder depths L %.3f R %.3f"), Rig.YawDeg, Rig.ShoulderW, Rig.HipW, Rig.TorsoLen, Rig.J[LM::LShoulder].Z, Rig.J[LM::RShoulder].Z);
	{
		// where the garment sits on the chest: per side, how far out it reaches and how high its top is
		// at three distances from the centre line (chest frame: x = the user's right, y up from the shoulder joints)
		const ReflectAR::FFrame Cf = Rig.ChestFrame();
		float OutL = 0, OutR = 0, Top[2][3] = { { -1, -1, -1 }, { -1, -1, -1 } };
		for (const V3& P : Cg.BodySection.Pos)
		{
			const V3 l = Cf.ToLocal(P);
			if (l.Y > -0.12f) { OutL = FMath::Min(OutL, l.X); OutR = FMath::Max(OutR, l.X); }
			for (int k = 0; k < 3; k++)
				if (FMath::Abs(FMath::Abs(l.X) - (0.08f + 0.04f * k)) < 0.01f) Top[l.X > 0][k] = FMath::Max(Top[l.X > 0][k], l.Y);
		}
		const V3 ls = Cf.ToLocal(Rig.J[LM::LShoulder]), rs = Cf.ToLocal(Rig.J[LM::RShoulder]), le = Cf.ToLocal(Rig.J[LM::LElbow]), re = Cf.ToLocal(Rig.J[LM::RElbow]);
		UE_LOG(LogTemp, Log, TEXT("[ReflectAR garment] reach L %.3f R %.3f | top at 8/12/16 cm: L %.3f %.3f %.3f  R %.3f %.3f %.3f | joints: Lsh (%.3f %.3f %.3f) Rsh (%.3f %.3f %.3f) Lel (%.3f %.3f %.3f) Rel (%.3f %.3f %.3f)"),
			OutL, OutR, Top[0][0], Top[0][1], Top[0][2], Top[1][0], Top[1][1], Top[1][2], ls.X, ls.Y, ls.Z, rs.X, rs.Y, rs.Z, le.X, le.Y, le.Z, re.X, re.Y, re.Z);
	}
	UE_LOG(LogTemp, Log, TEXT("[ReflectAR stats] avg %.0f fps, worst frame %.0f ms, cloth max %.1f ms, rebuilds +%d (last %.0f ms), verts %d"),
		StatN / FMath::Max(StatSum, 1e-3f), StatWorst * 1000.f, StatCloth, Rb - StatRebuilds, Cg.LastBuildMs, Cg.VertexCount());
	StatT = NowT; StatWorst = StatSum = StatCloth = 0; StatN = 0; StatRebuilds = Rb;
}

// Camera -> Mirror rotation, identical to perception/geometry.py: flip(-1, -1, 1) * tilt about x
static V3 CamToMirror(const FCamInfo& Ci, const V3& v)
{
	const float Th = FMath::DegreesToRadians(Ci.tilt), c = FMath::Cos(Th), s = FMath::Sin(Th);
	const V3 t(v.X, c * v.Y + s * v.Z, -s * v.Y + c * v.Z);
	return V3(-t.X, -t.Y, t.Z);
}
static V3 MirrorToCam(const FCamInfo& Ci, const V3& m)
{
	const float Th = FMath::DegreesToRadians(Ci.tilt), c = FMath::Cos(Th), s = FMath::Sin(Th);
	const V3 t(-m.X, -m.Y, m.Z);                       // flip is its own inverse
	return V3(t.X, c * t.Y - s * t.Z, s * t.Y + c * t.Z);   // tilt transposed
}

/** Body coords (unreflected) -> camera image (u / w, v / h) * depth: three affine rows. */
static void MaskRows(const FCamInfo& Ci, FVector4f Rows[3])
{
	auto Q = [&Ci](const V3& p)
	{
		const V3 Pc = MirrorToCam(Ci, V3(p.X, p.Y, -p.Z) - Ci.PosMirror);
		return V3(Ci.fx / Ci.w * Pc.X + Ci.cx / Ci.w * Pc.Z, Ci.fy / Ci.h * Pc.Y + Ci.cy / Ci.h * Pc.Z, Pc.Z);
	};
	const V3 O = Q(V3::ZeroVector), X = Q(VRight) - O, Y = Q(VUp) - O, Z = Q(VFwd) - O;
	Rows[0] = FVector4f(X.X, Y.X, Z.X, O.X);
	Rows[1] = FVector4f(X.Y, Y.Y, Z.Y, O.Y);
	Rows[2] = FVector4f(X.Z, Y.Z, Z.Z, O.Z);
}

static V3 CamPosBody(const FCamInfo& Ci) { return V3(Ci.PosMirror.X, Ci.PosMirror.Y, -Ci.PosMirror.Z); }

void AReflectARMirror::Tick(float Dt)
{
	Super::Tick(Dt);
	if (Garments.Num() == 0) return;
	LogStats(Dt);
	Tracking->Poll();
	HandleInput();
	if (bLatencyTest) LatencyTick();
	const double NowT = FTrackingClient::Now();
	const TSharedPtr<FTrackingFrame> F = Tracking->Latest;
	const bool bFresh = Tracking->IsConnected() && F.IsValid() && NowT - Tracking->LastFrameTime < 0.5;
	bTracked = bFresh && F->bTracked;
	BrowseDrag = bTracked ? FMath::Clamp(F->SwipeProgress, -1.f, 1.f) : 0.f;
	DevTick(NowT);
	// (only when it changes: setting the console variable every frame is not free)
	if (const float MaxFps = bTracked || Visible > 0.f ? 60.f : 30.f; GEngine && GEngine->GetMaxFPS() != MaxFps) GEngine->SetMaxFPS(MaxFps);
	if (bTracked)
	{
		// Mirror: the real reflection has no delay, so aim for the moment this frame is on screen.
		// CameraFeed: match the (equally delayed) image under the overlay instead.
		// (its age against the last message's, not the clock's: when the camera stalls the picture stands
		// still, and the garment stepped ahead of it to where the body would have been by now)
		const bool bMatchFeed = Mode == EMirrorViewMode::CameraFeed && Tracking->LastFrameTime - Tracking->FeedCaptureTime < 0.5;
		const double Target = bMatchFeed ? Tracking->FeedCaptureTime : NowT + Tracking->DisplayLatency() + LeadMs * 0.001;
		Tracking->Predict(Target, bPredict, bPredict && !bMatchFeed);
		if (!bHadBody) Shape.Reset(Rig);                  // a new person: measure them from scratch
		Rig.bDepthMeasured = F->bSensorDepth;
		for (int k = 0; k < 2; k++) Rig.ArmLen[k] = F->Arms.Num() == 2 ? F->Arms[k] : 0.f;
		if (F->Cam.Valid()) Rig.CamPos = CamPosBody(F->Cam);     // depth is stabilised along the camera's lines of sight
		// Over the camera's picture the body moves when the picture does, at half this frame rate. The
		// rig's own filters went on moving the arms in the frames between, over a picture that stood still.
		RigDt += Dt;
		const bool bNew = !bHadBody || NowT - LastTracked > 0.5;
		if (bNew || !bMatchFeed || Target != RigT || !Rig.Valid)
		{
			Rig.Update(Tracking->Joints, Tracking->Visibility, RigDt, bNew);
			RigDt = 0.f; RigT = Target;
		}
		// back after a gap: the body is somewhere else, and the cloth goes there with it. Left to
		// inertia, it was dragged across the picture and torn over the arms.
		if (bHadBody && NowT - LastTracked > 0.15) for (FGarmentSlot& G : Garments) G.Sim->Carried();
		bHadBody = true;
		LastTracked = NowT;
	}
	if (!bTracked || F->Range != TEXT("ok")) Rig.MeasuredFor = 0;
	// Hold the last pose 0.8 s (most dropouts are over by then), then fade over 0.3 s. Out of range
	// the garment stays solid: the camera image is dimmed and a prompt says where to stand, and a
	// see-through garment shows its own far side and the user's clothes through it.
	const float FadeTo = !bHadBody || NowT - LastTracked > 0.8 ? 0.f : 1.f;
	Visible = FMath::FInterpConstantTo(Visible, FadeTo, Dt, 1.f / 0.3f);
	if (Visible <= 0.f && NowT - LastTracked > 0.8) bHadBody = false;

	const bool bMirror = Mode == EMirrorViewMode::Mirror;
	MirrorWorld->SetRelativeScale3D(FVector(100.0, 100.0, bMirror ? -100.0 : 100.0));   // body z, after the basis change
	// key light from above and only a little to one side, falling on the (real or reflected) front of
	// the body: further to the side, the head's stand-in (larger than the head) throws a hard shadow
	// across one shoulder of the garment, which reads as a piece missing beside the neck
	const float Zs = bMirror ? 1.f : -1.f;
	for (UDirectionalLightComponent* L : { KeyLight, BounceLight }) L->SetWorldRotation(BodyDirToUE(V3(0.2f, -0.5f, Zs)).Rotation());
	// The garments stand in the user's room, so they are lit like it: as bright as the camera image's
	// white surfaces (a white garment at the fixed light levels renders at 0.92; clothes on a person
	// are a little darker than the walls around them) and with half of their colour cast.
	FLinearColor Want(1.f, 1.f, 1.f, 1.f);
	const FLinearColor Fw = Tracking->FeedWhite;
	if (bMatchRoomLight && !bMirror && Fw.A > 0.f)
	{
		const float Lum = FMath::Max(0.2126f * Fw.R + 0.7152f * Fw.G + 0.0722f * Fw.B, 1e-3f);
		const float Gain = FMath::Clamp(0.75f * Lum / 0.92f, 0.2f, 1.2f);
		Want = FLinearColor(Gain * FMath::Lerp(1.f, Fw.R / Lum, 0.5f), Gain * FMath::Lerp(1.f, Fw.G / Lum, 0.5f), Gain * FMath::Lerp(1.f, Fw.B / Lum, 0.5f), 1.f);
	}
	RoomLight = FMath::Lerp(RoomLight, Want, 1.f - FMath::Exp(-Dt / 1.f));
	const float RoomMax = FMath::Max3(RoomLight.R, RoomLight.G, RoomLight.B);
	const FLinearColor RoomTint(RoomLight.R / RoomMax, RoomLight.G / RoomMax, RoomLight.B / RoomMax);
	for (UDirectionalLightComponent* L : { KeyLight, BounceLight, FillLight }) L->SetLightColor(RoomTint, false);
	KeyLight->SetIntensity(KeyLux * ShadowShare * RoomMax);
	BounceLight->SetIntensity(KeyLux * (1.f - ShadowShare) * RoomMax);
	FillLight->SetIntensity(FillLux * RoomMax);
	FillLight->SetWorldRotation(BodyDirToUE(V3(-0.7f, -0.2f, Zs)).Rotation());

	// ---- garments: background builds for all, so swiping never waits; simulate the one worn
	if (Rig.Valid) for (FGarmentSlot& G : Garments) G.Sim->Prepare(NowT);
	FGarmentSlot& G = Garments[Current];
	const bool bShow = Visible > 0.001f && Rig.Valid;
	if (bShow)
	{
		G.Sim->Alpha = Visible;
		// Body coords follow the glass. A mirror leaning back stands the user at an angle in them, and
		// cloth has to fall along the real vertical, not along the glass.
		const float Lean = F.IsValid() ? FMath::DegreesToRadians(F->Screen.LeanBackDeg) : 0.f;
		G.Sim->Fall = V3(0.f, -FMath::Cos(Lean), FMath::Sin(Lean));
		// what the camera sees of the user's own clothes, for the garment to cover (in the camera's picture
		// only: seen from the user's eyes, in the mirror, the same places are not where the garment ends)
		G.Sim->Picture.Px = nullptr;
		if (Mode == EMirrorViewMode::CameraFeed && bTracked && F->bParts && F->Cam.Valid() && Tracking->Mask() && NowT - Tracking->MaskCaptureTime < 0.3)
		{
			FPicture& Pic = G.Sim->Picture;
			Pic.Px = &Tracking->MaskBytes; Pic.W = Tracking->MaskW; Pic.H = Tracking->MaskH; Pic.T = Tracking->MaskCaptureTime;
			MaskRows(F->Cam, Pic.Rows);
			Pic.CamPos = CamPosBody(F->Cam);
			V3 Was[LM::Count];
			Tracking->PoseAt(Tracking->MaskCaptureTime, Was);
			Pic.Shift = V3::ZeroVector;
			for (int i : { LM::LShoulder, LM::RShoulder, LM::LHip, LM::RHip }) Pic.Shift += (Tracking->Joints[i] - Was[i]) * 0.25f;
		}
		G.Sim->Step(Dt, NowT);
		if (G.Sim->HasMesh()) { UploadGarment(G); ApplyMaterials(G, Visible); }
	}
	G.Mesh->SetVisibility(bShow && G.Sim->HasMesh());
	G.Trims->SetVisibility(bShow && G.Sim->HasMesh() && G.bHasTrims);

	// ---- person mask: trims the occluders, and measures the user's build a few times a second
	const bool bMaskFresh = bTracked && Tracking->Mask() && NowT - Tracking->MaskCaptureTime < 0.3;
	// (when everything stops coming the picture stands still too, and the mask that went with it still fits)
	const bool bMaskOn = bTrimToMask && Tracking->Mask() && F.IsValid() && (bTracked || !bFresh) && FMath::Min(NowT, Tracking->LastFrameTime) - Tracking->MaskCaptureTime < 0.3;
	// the depth camera's own measurement of the build wins over the mask's silhouette
	const bool bShapeMeasured = bTracked && F->Range == TEXT("ok") && Shape.Apply(F->ShapeA, F->ShapeD, Rig, Dt);
	if (bShapeMeasured) Shape.ApplyMould(F->ShapeGZ, F->ShapeSh, Rig, Dt);
	if (bMaskFresh)
	{
		Tracking->PoseAt(Tracking->MaskCaptureTime, MaskJoints);
		if (!bShapeMeasured && F->Range == TEXT("ok") && GFrameCounter % 4 == 0 && F->Cam.Valid())
		{
			FVector4f Rows[3];
			MaskRows(F->Cam, Rows);
			Shape.Measure(Tracking->MaskBytes, Tracking->MaskW, Tracking->MaskH, Rows, MaskJoints, Rig, CamPosBody(F->Cam), Dt * 4.f);
		}
	}
	static const bool bDevNoProxy = FParse::Param(FCommandLine::Get(), TEXT("ReflectARNoProxy"));   // garments alone, nothing hidden behind the body
	UpdateProxy(Rig.Valid && Visible > 0.f && !bDevNoProxy, bMaskOn);
	UpdateFeedQuad();
	Cube->SetVisibility(bCubeTest && bMirror);
	if (bCubeTest && bMirror && F.IsValid())
	{
		// MirrorWorld mirrors body z, so the cube sits at the reflected 0.75 m
		Cube->SetRelativeLocation(ToFV(V3(F->Screen.WM / 2, F->Screen.HM / 2, -0.75f)));
		Cube->SetRelativeRotation(FRotator(20, 30, 0));
	}
	UpdateCamera();
	SetParams(bMaskOn);
	bMaskOnShown = bMaskOn;
}

// Built when the debug overlay draws it, not every frame: everything it shows is set in Tick.
FString AReflectARMirror::LatencyLine() const
{
	return FString::Printf(TEXT("%slatency %.0f ms  ·  prediction %s  lead %+.0f ms  [P] [ [ ] ]  ·  occlusion %s [O]"),
		bLatencyTest ? TEXT("LATENCY TEST [L]  ·  ") : TEXT(""), Tracking->LatencyMs, bPredict ? *FString::Printf(TEXT("+%.0f ms"), Tracking->HorizonMs) : TEXT("off"), LeadMs,
		bMaskOnShown ? TEXT("person mask") : TEXT("capsules"));
}

void AReflectARMirror::UpdateProxy(bool bOn, bool bMaskOn)
{
	const FGarmentSpec& Sp = GarmentCatalog()[Current];
	// The parts are told apart from the camera's place. The mirror is drawn from the user's eyes, where a
	// hand put in front of everything bites into its own cuff.
	const bool bParts = Mode == EMirrorViewMode::CameraFeed && Tracking->Latest.IsValid() && Tracking->Latest->bParts;
	// On the camera view the mask was cut from the very picture shown, so a part is trimmed exactly where it
	// is drawn. The rig's joints are not quite the mask's (arms are kept to their lengths and out of the
	// torso), and taken for movement that slid the mask off a hand and drew the shirt beside it.
	const V3* Then = Mode == EMirrorViewMode::CameraFeed ? Rig.J : MaskJoints;
	Proxy.Update(Rig, bOn, Sp.bTank ? 0.f : Sp.Sleeve, bMaskOn ? Then : nullptr, Garments[Current].Sim.Get(), bParts);
	ProxyMesh->SetVisibility(Proxy.bVisible);
	if (!Proxy.bVisible) return;
	TArray<FVector>& V = GUpload.V; TArray<FVector>& N = GUpload.N; TArray<FProcMeshTangent>& T = GUpload.T;
	TArray<FVector2D>& UV = GUpload.UV; TArray<FVector2D>& U1 = GUpload.U1; TArray<FVector2D>& U2 = GUpload.U2; TArray<FVector2D>& U3 = GUpload.U3;
	ToUE(Proxy.Mesh, V, N, UV, T);
	auto Conv = [](const TArray<V2>& In, TArray<FVector2D>& Out) { Out.SetNumUninitialized(In.Num(), EAllowShrinking::No); for (int i = 0; i < In.Num(); i++) Out[i] = FVector2D(In[i].X, In[i].Y); };
	Conv(Proxy.UV1, U1); Conv(Proxy.UV2, U2); Conv(Proxy.UV3, U3);
	if (!bProxyCreated) { ProxyMesh->CreateMeshSection(0, V, Proxy.Mesh.Tris, N, UV, U1, U2, U3, TArray<FColor>(), T, false); bProxyCreated = true; }
	else ProxyMesh->UpdateMeshSection(0, V, N, UV, U1, U2, U3, TArray<FColor>(), T);
	// the textures only when they are other ones (new ones are made when the image's size changes)
	UTexture2D* MaskT = Tracking->Mask(); UTexture2D* FeedT = Tracking->Feed();
	if (!bProxyTexSet || ProxyMaskSet != MaskT) { ProxyMat->SetTextureParameterValue(TEXT("MaskTex"), MaskT); ProxyMaskSet = MaskT; }
	if (!bProxyTexSet || ProxyFeedSet != FeedT) { ProxyMat->SetTextureParameterValue(TEXT("FeedTex"), FeedT); ProxyFeedSet = FeedT; }
	bProxyTexSet = true;
}

void AReflectARMirror::UpdateFeedQuad()
{
	const TSharedPtr<FTrackingFrame> F = Tracking->Latest;
	const bool bOn = Mode == EMirrorViewMode::CameraFeed && F.IsValid() && F->Cam.Valid() && Tracking->Feed();
	FeedQuad->SetVisibility(bOn);
	if (!bOn) return;
	if (UTexture2D* FeedT = Tracking->Feed(); !bFeedTexSet || FeedTexSet != FeedT) { FeedMat->SetTextureParameterValue(TEXT("FeedTex"), FeedT); FeedTexSet = FeedT; bFeedTexSet = true; }
	FeedMat->SetScalarParameterValue(TEXT("Dim"), F->Range == TEXT("ok") || !F->bTracked ? 1.f : 0.6f);
	const FCamInfo& Ci = F->Cam;
	// The quad's corners depend on the camera alone (its intrinsics, tilt and position), which changes
	// only during calibration: built and uploaded again only when one of those values is another.
	{
		const FCamInfo& L = FeedQuadCam;
		if (bFeedCreated && Ci.fx == L.fx && Ci.fy == L.fy && Ci.cx == L.cx && Ci.cy == L.cy && Ci.w == L.w && Ci.h == L.h && Ci.tilt == L.tilt
			&& Ci.PosMirror.X == L.PosMirror.X && Ci.PosMirror.Y == L.PosMirror.Y && Ci.PosMirror.Z == L.PosMirror.Z) return;
	}
	constexpr float D = 15.f;
	const V2 Px[4] = { V2(0, 0), V2(Ci.w, 0), V2(Ci.w, Ci.h), V2(0, Ci.h) };
	FMeshSection Q;
	for (int i = 0; i < 4; i++)
	{
		const V3 Pc((Px[i].X - Ci.cx) * D / Ci.fx, (Px[i].Y - Ci.cy) * D / Ci.fy, D);
		const V3 Pm = CamToMirror(Ci, Pc) + Ci.PosMirror;
		Q.Pos.Add(V3(Pm.X, Pm.Y, -Pm.Z));
		Q.Nrm.Add(-VFwd);
		Q.Tan.Add(V4(1, 0, 0, 1));
		Q.UV.Add(V2(Px[i].X / Ci.w, Px[i].Y / Ci.h));    // texture row 0 = image top
	}
	Q.Tris = { 0, 1, 2, 0, 2, 3 };
	Upload(FeedQuad, 0, Q, !bFeedCreated);
	bFeedCreated = true;
	FeedQuadCam = Ci;
}

// ======================================================================== camera
static FMatrix ViewRotation(const FVector& R, const FVector& U, const FVector& Fw)
{
	// world -> view, row vectors: v_view = v_world * M, so the columns are the view axes
	return FMatrix(FPlane(R.X, U.X, Fw.X, 0), FPlane(R.Y, U.Y, Fw.Y, 0), FPlane(R.Z, U.Z, Fw.Z, 0), FPlane(0, 0, 0, 1));
}

/** Reversed-Z, infinite far: clip = (P00 x + P20 z, P11 y + P21 z, near, z). */
static FMatrix Projection(float P00, float P20, float P11, float P21, float NearCm)
{
	return FMatrix(FPlane(P00, 0, 0, 0), FPlane(0, P11, 0, 0), FPlane(P20, P21, 0, 1), FPlane(0, 0, NearCm, 0));
}

void AReflectARMirror::UpdateCamera()
{
	const TSharedPtr<FTrackingFrame> F = Tracking->Latest;
	if (!F.IsValid() || !F->Cam.Valid()) { MirrorView.bValid = false; return; }
	constexpr float Near = 0.05f;
	FMirrorView& V = MirrorView;
	if (Mode == EMirrorViewMode::CameraFeed)
	{
		// the webcam's pose and intrinsics; the image is mirrored by flipping the view's x axis,
		// so Unreal sees a reflected view and flips culling itself
		const FCamInfo& Ci = F->Cam;
		auto Dir = [&Ci](const V3& c) { const V3 m = CamToMirror(Ci, c); return V3(m.X, m.Y, -m.Z); };
		V.EyeB = CamPosBody(Ci);
		V.RightB = -Dir(VRight);
		V.UpB = Dir(-VUp);                                // camera y points down
		V.FwdB = Dir(VFwd);
		V.P00 = 2.f * Ci.fx / Ci.w; V.P20 = 1.f - 2.f * Ci.cx / Ci.w;
		V.P11 = 2.f * Ci.fy / Ci.h; V.P21 = 1.f - 2.f * Ci.cy / Ci.h;
	}
	else
	{
		// off-axis frustum from the eye through the screen rectangle (Kooima)
		const FScreenInfo& Sc = F->Screen;
		const V3 Eye = bHadBody ? Tracking->Eye : V3(Sc.WM / 2, Sc.HM / 2 + 0.25f, -1.5f);
		const V3 Pa = V3::ZeroVector, Pb(Sc.WM, 0, 0), Pc(0, Sc.HM, 0);
		const V3 Vr = Normalized(Pb - Pa), Vu = Normalized(Pc - Pa);
		const V3 Vn = Normalized(Cross(Vu, Vr));          // toward the viewer (body z < 0)
		const V3 Va = Pa - Eye, Vb = Pb - Eye, Vc = Pc - Eye;
		const float D = -Dot(Va, Vn);
		if (D < 0.05f) return;                            // keep last frame's view
		float L = Dot(Vr, Va) * Near / D, R = Dot(Vr, Vb) * Near / D;
		float B = Dot(Vu, Va) * Near / D, T = Dot(Vu, Vc) * Near / D;
		// calibrated picture size: larger or smaller about the chest (which stays where it is)
		const float Zoom = Sc.Scale * ScaleAdjust;
		if (Zoom != 1.f)
		{
			float Px = (L + R) * 0.5f, Py = (B + T) * 0.5f;
			const V3 Ch = (Tracking->Joints[LM::LShoulder] + Tracking->Joints[LM::RShoulder] + Tracking->Joints[LM::LHip] + Tracking->Joints[LM::RHip]) * 0.25f - Eye;
			const float Dc = -Dot(Ch, Vn);
			if (bHadBody && Dc > 0.1f) { Px = Dot(Vr, Ch) * Near / Dc; Py = Dot(Vu, Ch) * Near / Dc; }
			L = Px + (L - Px) / Zoom; R = Px + (R - Px) / Zoom; B = Py + (B - Py) / Zoom; T = Py + (T - Py) / Zoom;
		}
		V.EyeB = Eye; V.RightB = Vr; V.UpB = Vu; V.FwdB = -Vn;
		V.P00 = 2.f * Near / (R - L); V.P20 = -(R + L) / (R - L);
		V.P11 = 2.f * Near / (T - B); V.P21 = -(T + B) / (T - B);
	}
	V.Origin = BodyToUE(V.EyeB);
	V.Rotation = ViewRotation(BodyDirToUE(V.RightB), BodyDirToUE(V.UpB), BodyDirToUE(V.FwdB));
	V.Projection = Projection(V.P00, V.P20, V.P11, V.P21, Near * 100.f);
	V.bValid = true;
}

bool AReflectARMirror::BodyToScreen(const V3& P, const FVector2D& Size, FVector2D& Out) const
{
	const FMirrorView& V = MirrorView;
	if (!V.bValid) return false;
	const V3 d = P - V.EyeB;
	const float x = Dot(d, V.RightB), y = Dot(d, V.UpB), z = Dot(d, V.FwdB);
	if (z < 1e-3f) return false;
	const float Nx = (V.P00 * x + V.P20 * z) / z, Ny = (V.P11 * y + V.P21 * z) / z;
	Out = FVector2D((Nx + 1.f) * 0.5f * Size.X, (1.f - Ny) * 0.5f * Size.Y);
	return true;
}

// ======================================================================== material globals
void AReflectARMirror::SetParams(bool bMaskOn)
{
	if (!Params) return;
	UMaterialParameterCollectionInstance* P = GetWorld()->GetParameterCollectionInstance(Params);
	if (!P) return;
	// the parameters' names, made once (33 of them: making a name from text every frame is a string format and a table lookup each)
	struct FNames
	{
		FName MaskM[3], W2B[3], CoverA[FBodyProxy::MaxCover], CoverB[FBodyProxy::MaxCover];
		const FName CamBody = TEXT("CamBody"), Flags = TEXT("Flags"), AmbientP = TEXT("Ambient");
		FNames()
		{
			for (int i = 0; i < 3; i++) { MaskM[i] = *FString::Printf(TEXT("MaskM%d"), i); W2B[i] = *FString::Printf(TEXT("W2B%d"), i); }
			for (int i = 0; i < FBodyProxy::MaxCover; i++) { CoverA[i] = *FString::Printf(TEXT("CoverA%d"), i); CoverB[i] = *FString::Printf(TEXT("CoverB%d"), i); }
		}
	};
	static const FNames Names;
	const TSharedPtr<FTrackingFrame> F = Tracking->Latest;
	if (F.IsValid() && F->Cam.Valid())
	{
		FVector4f Rows[3];
		MaskRows(F->Cam, Rows);
		for (int r = 0; r < 3; r++) P->SetVectorParameterValue(Names.MaskM[r], FLinearColor(Rows[r].X, Rows[r].Y, Rows[r].Z, Rows[r].W));
	}
	// Unreal world (cm) -> body coords: rows of the inverse of MirrorWorld's transform
	const FMatrix W2B = MirrorWorld->GetComponentTransform().ToMatrixWithScale().Inverse();
	for (int k = 0; k < 3; k++)
		P->SetVectorParameterValue(Names.W2B[k], FLinearColor(W2B.M[0][k], W2B.M[1][k], W2B.M[2][k], W2B.M[3][k]));
	// the viewpoint in body coords (MirrorWorld's frame: reflected in Mirror mode)
	if (MirrorView.bValid)
	{
		const FVector Cb = W2B.TransformPosition(MirrorView.Origin);
		P->SetVectorParameterValue(Names.CamBody, FLinearColor(Cb.X, Cb.Y, Cb.Z, 0));
	}
	for (int i = 0; i < FBodyProxy::MaxCover; i++)
	{
		const FCapsuleB C = i < Proxy.Cover.Num() ? Proxy.Cover[i] : FCapsuleB();
		P->SetVectorParameterValue(Names.CoverA[i], FLinearColor(C.a.X, C.a.Y, C.a.Z, C.r));
		P->SetVectorParameterValue(Names.CoverB[i], FLinearColor(C.b.X, C.b.Y, C.b.Z, 0));
	}
	const bool bFeedOn = Mode == EMirrorViewMode::CameraFeed && F.IsValid() && F->Cam.Valid() && Tracking->Feed();
	const float FeedOn = bFeedOn ? (F->Range == TEXT("ok") || !F->bTracked ? 1.f : 0.6f) : 0.f;
	P->SetVectorParameterValue(Names.Flags, FLinearColor(FeedOn, 0.5f, float(Proxy.Cover.Num()), bShowProxy ? 1.f : 0.f));
	P->SetVectorParameterValue(Names.AmbientP, FLinearColor(Ambient * RoomLight.R, Ambient * RoomLight.G, Ambient * 1.04f * RoomLight.B, 0.f));
}
