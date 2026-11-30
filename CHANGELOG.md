# Changelog

## [0.10.0](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.9.0...v0.10.0) (2026-11-30)


### Features

* **activities:** add power-positive safe holds and fault guidance ([#335](https://github.com/CosmicFrontierLabs/coast-sim/issues/335)) ([e07cebe](https://github.com/CosmicFrontierLabs/coast-sim/commit/e07cebe18d80813ac33800cd193abd9a6c530402))
* **activities:** hold scheduled activities in an ACTIVITY ACS mode, and give every ACS mode a color ([#356](https://github.com/CosmicFrontierLabs/coast-sim/issues/356)) ([a75e30c](https://github.com/CosmicFrontierLabs/coast-sim/commit/a75e30cd37994bed5fc5a8b810b91243501dcbdb))
* **activities:** support fixed hold and firing attitudes ([#334](https://github.com/CosmicFrontierLabs/coast-sim/issues/334)) ([0fd5567](https://github.com/CosmicFrontierLabs/coast-sim/commit/0fd556740e88d758b3529046391c545f95f173ed))
* add battery constraint to schedulers ([#309](https://github.com/CosmicFrontierLabs/coast-sim/issues/309)) ([268e993](https://github.com/CosmicFrontierLabs/coast-sim/commit/268e9939e3d28fdb96bfea4d8f3504c8271ba50a))
* add constraint for data recorder fullness when scheduling ([#305](https://github.com/CosmicFrontierLabs/coast-sim/issues/305)) ([7c2cf02](https://github.com/CosmicFrontierLabs/coast-sim/commit/7c2cf020187f23ba54eb12d2348a80039565ee90))
* add CP-SAT scheduler ([#299](https://github.com/CosmicFrontierLabs/coast-sim/issues/299)) ([d08f400](https://github.com/CosmicFrontierLabs/coast-sim/commit/d08f4009214c285231e14ec2a70ea243602193b3))
* add dynamic target merit and update too handling ([#262](https://github.com/CosmicFrontierLabs/coast-sim/issues/262)) ([01ab686](https://github.com/CosmicFrontierLabs/coast-sim/commit/01ab68665868da966a74d73e5a0ae4fca0809530))
* add local search scheduler ([#296](https://github.com/CosmicFrontierLabs/coast-sim/issues/296)) ([82e9525](https://github.com/CosmicFrontierLabs/coast-sim/commit/82e9525cc41cf7abb348809699aa0562fc473620))
* add long range scheduler ([#302](https://github.com/CosmicFrontierLabs/coast-sim/issues/302)) ([270f72c](https://github.com/CosmicFrontierLabs/coast-sim/commit/270f72c587bf81c70f7e56be7986d9cb175e662f))
* add recorder constraints to dispatch scheduler ([#310](https://github.com/CosmicFrontierLabs/coast-sim/issues/310)) ([#315](https://github.com/CosmicFrontierLabs/coast-sim/issues/315)) ([17fd841](https://github.com/CosmicFrontierLabs/coast-sim/commit/17fd8418aa454579a483e5d2aea8d59ecdd42f67))
* add rolling horizon DITL simulator ([#293](https://github.com/CosmicFrontierLabs/coast-sim/issues/293)) ([2efbd3a](https://github.com/CosmicFrontierLabs/coast-sim/commit/2efbd3a9d96823a9778cf216f7379fd40ece7e4f))
* add scheduler / DITL type to configuration ([#300](https://github.com/CosmicFrontierLabs/coast-sim/issues/300)) ([642980f](https://github.com/CosmicFrontierLabs/coast-sim/commit/642980f94049561432b3c4b9f7d98fcc75756016))
* add too interruption rules ([#301](https://github.com/CosmicFrontierLabs/coast-sim/issues/301)) ([40ac796](https://github.com/CosmicFrontierLabs/coast-sim/commit/40ac7965b00f88ec088e9a85c7eac25a15db2e10))
* allocator data budget benchmark ([#317](https://github.com/CosmicFrontierLabs/coast-sim/issues/317)) ([71c682a](https://github.com/CosmicFrontierLabs/coast-sim/commit/71c682a2ff63e4fb38a79c46e5cb5ec69b7b5f1f))
* **comms:** make the minimum pass length configurable ([#351](https://github.com/CosmicFrontierLabs/coast-sim/issues/351)) ([971b595](https://github.com/CosmicFrontierLabs/coast-sim/commit/971b595ea7e55bc749bc9b492c27fb7eb8cb5b3a))
* configurable momentum wheels with per-wheel limits ([#341](https://github.com/CosmicFrontierLabs/coast-sim/issues/341)) ([868f538](https://github.com/CosmicFrontierLabs/coast-sim/commit/868f538e7aa0e693704d838a3b0284695565aa59))
* **constraints:** add shared eclipse observing policy ([#332](https://github.com/CosmicFrontierLabs/coast-sim/issues/332)) ([39c4b4b](https://github.com/CosmicFrontierLabs/coast-sim/commit/39c4b4b9024a3254e1c52a0c3176daf7df1759fe))
* **constraints:** constraints and constraint parameters set on one target ([#355](https://github.com/CosmicFrontierLabs/coast-sim/issues/355)) ([3c23791](https://github.com/CosmicFrontierLabs/coast-sim/commit/3c237911ff7db47c00a06e257f9962c98f3c47f7))
* contacts and antennas ([#318](https://github.com/CosmicFrontierLabs/coast-sim/issues/318)) ([7818074](https://github.com/CosmicFrontierLabs/coast-sim/commit/7818074dbb9b228419685cf2501c8022092562c0))
* enforce momentum capacity during scheduling and execution ([#288](https://github.com/CosmicFrontierLabs/coast-sim/issues/288)) ([2087448](https://github.com/CosmicFrontierLabs/coast-sim/commit/20874489c9138753b5d9f498462ea4dfc0598691))
* **exports:** add executed attitude engineering formats ([#330](https://github.com/CosmicFrontierLabs/coast-sim/issues/330)) ([755d3b2](https://github.com/CosmicFrontierLabs/coast-sim/commit/755d3b24cdae8de1250001a0fb95649db80ce4e7))
* instrument modes ([#321](https://github.com/CosmicFrontierLabs/coast-sim/issues/321)) ([685e971](https://github.com/CosmicFrontierLabs/coast-sim/commit/685e97104954405e126d4ea1aa6b6ef49bea6708))
* interpolate the orbit with rust-ephem 0.17 for momentum tracking ([#342](https://github.com/CosmicFrontierLabs/coast-sim/issues/342)) ([dcaf772](https://github.com/CosmicFrontierLabs/coast-sim/commit/dcaf7721b830effd59ee6f305f7229ccaf23cab6))
* model finite single-axis array drives ([#248](https://github.com/CosmicFrontierLabs/coast-sim/issues/248)) ([a5388a8](https://github.com/CosmicFrontierLabs/coast-sim/commit/a5388a8d6e2317580236a23bb19584f48140facc))
* model independent computer stores and shared downlink capacity ([#316](https://github.com/CosmicFrontierLabs/coast-sim/issues/316)) ([cdc7051](https://github.com/CosmicFrontierLabs/coast-sim/commit/cdc7051c8ab0e647061632777d3f02fffac94c74))
* model mounted science-instrument attitudes ([#129](https://github.com/CosmicFrontierLabs/coast-sim/issues/129)) ([26758a5](https://github.com/CosmicFrontierLabs/coast-sim/commit/26758a5320ddf97dec78cdc9f2dfe64c742c9bb8))
* moving targets and the spacecraft frame ([#326](https://github.com/CosmicFrontierLabs/coast-sim/issues/326)) ([42873d3](https://github.com/CosmicFrontierLabs/coast-sim/commit/42873d3a4debdfbe0fd7f6734c95873b62399c27))
* planner behaviour and program ([#340](https://github.com/CosmicFrontierLabs/coast-sim/issues/340)) ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* priority planner follows dynamic merit and fills occultation gaps ([#294](https://github.com/CosmicFrontierLabs/coast-sim/issues/294)) ([fb37653](https://github.com/CosmicFrontierLabs/coast-sim/commit/fb376535521911e8b9a71397826dbe73197981a5))
* **radiator:** model the Earth's load on a radiator by distance, with infrared absorption by emissivity and reflected sunlight ([#358](https://github.com/CosmicFrontierLabs/coast-sim/issues/358)) ([c1a588c](https://github.com/CosmicFrontierLabs/coast-sim/commit/c1a588cea81832b1b6a718d791db3636a64a8b5f))
* **requirements:** check mission requirements against a plan and a run ([#357](https://github.com/CosmicFrontierLabs/coast-sim/issues/357)) ([a42f843](https://github.com/CosmicFrontierLabs/coast-sim/commit/a42f8434e08903637a421dcdcb43b77cf72cb5cb))
* sequences, activities, specified rolls ([#320](https://github.com/CosmicFrontierLabs/coast-sim/issues/320)) ([8c05eb6](https://github.com/CosmicFrontierLabs/coast-sim/commit/8c05eb6f9fb81165f179b8accfadcaac11e750c2))
* stored momentum, unloading, thruster dumps and the momentum of slews ([#323](https://github.com/CosmicFrontierLabs/coast-sim/issues/323)) ([893e77a](https://github.com/CosmicFrontierLabs/coast-sim/commit/893e77a8fb5591bbe24b3a510ee50664308c2e19))
* target scheduler refactor ([#290](https://github.com/CosmicFrontierLabs/coast-sim/issues/290)) ([54fa60f](https://github.com/CosmicFrontierLabs/coast-sim/commit/54fa60f45f6d7a61356df4b883ab8faef1b16a39))
* track gravity-gradient momentum ([#250](https://github.com/CosmicFrontierLabs/coast-sim/issues/250)) ([414ef08](https://github.com/CosmicFrontierLabs/coast-sim/commit/414ef08d5b8af867a10fad7420299134ab7665f7))
* update how science/housekeeping data generation is modeled ([#304](https://github.com/CosmicFrontierLabs/coast-sim/issues/304)) ([87a33b1](https://github.com/CosmicFrontierLabs/coast-sim/commit/87a33b123cc528b6a2cd50589696a445de661770))
* use rust-ephem for route calculations ([#325](https://github.com/CosmicFrontierLabs/coast-sim/issues/325)) ([c76e101](https://github.com/CosmicFrontierLabs/coast-sim/commit/c76e101c0c45b2936534e1cc89a43f1e84d938ca))
* **verification:** add exact program repeatability checks ([#337](https://github.com/CosmicFrontierLabs/coast-sim/issues/337)) ([1f6de0d](https://github.com/CosmicFrontierLabs/coast-sim/commit/1f6de0d301b9f911f11037d8096ddbe998a335f4))
* visit windows, dispatch look-ahead and sequence fixes ([#322](https://github.com/CosmicFrontierLabs/coast-sim/issues/322)) ([9b2efee](https://github.com/CosmicFrontierLabs/coast-sim/commit/9b2efee807d44d4ca96cdc15b16b2b40c5293b7f))
* **visualization:** render configured spacecraft surfaces ([#333](https://github.com/CosmicFrontierLabs/coast-sim/issues/333)) ([d65d1a4](https://github.com/CosmicFrontierLabs/coast-sim/commit/d65d1a4378e1dde0d74120f9188b3f998a7bb0f2))


### Bug Fixes

* **activities:** preserve holds during emergency recharge ([#336](https://github.com/CosmicFrontierLabs/coast-sim/issues/336)) ([6b555f2](https://github.com/CosmicFrontierLabs/coast-sim/commit/6b555f205ae0e0396727156ac2e1254518dec5f7))
* backport continuous tracking momentum forecasts ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* bugs ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* **charging:** pay an observation's teardown before emergency charging ([#346](https://github.com/CosmicFrontierLabs/coast-sim/issues/346)) ([6b3b38d](https://github.com/CosmicFrontierLabs/coast-sim/commit/6b3b38df15f7f168703b5aa78a582ff7a78cb7ef))
* **comms:** preserve continuous ground-station coverage ([#339](https://github.com/CosmicFrontierLabs/coast-sim/issues/339)) ([9d84a08](https://github.com/CosmicFrontierLabs/coast-sim/commit/9d84a08f5e37cc4adab8d0960d4beeb567ec09f1))
* **constraints:** treat stray light as roll-dependent ([#348](https://github.com/CosmicFrontierLabs/coast-sim/issues/348)) ([221107f](https://github.com/CosmicFrontierLabs/coast-sim/commit/221107f50dce643b4656e02f236d32f77e387b0e))
* credit interruptions to the collecting visit ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* **dispatch:** admit protected visits only when every step fits ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* emergency charging interfering with ground contacts ([#281](https://github.com/CosmicFrontierLabs/coast-sim/issues/281)) ([d441716](https://github.com/CosmicFrontierLabs/coast-sim/commit/d4417169a4de4ded3db06f5a01e2db35dad145c8))
* enforce continuous attitude execution across ACS modes ([#259](https://github.com/CosmicFrontierLabs/coast-sim/issues/259)) ([4b66c9b](https://github.com/CosmicFrontierLabs/coast-sim/commit/4b66c9bef17d2d9a53853e93c67bc14ff39e0ed6))
* exclude sequence overhead from science budgets ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* fixes to non-queue scheduled ditl. Unify validation. Break out schedulers. ([#261](https://github.com/CosmicFrontierLabs/coast-sim/issues/261)) ([60b3b7c](https://github.com/CosmicFrontierLabs/coast-sim/commit/60b3b7c2ed6c9b9be7b89747207d0a5cccecf98e))
* forecast momentum along committed slews ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* invalidate planner visibility when a track is replaced ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* isolate dispatch request histories and program ToO state ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* isolate fault state and preserve per-run reports ([#286](https://github.com/CosmicFrontierLabs/coast-sim/issues/286)) ([78f4d73](https://github.com/CosmicFrontierLabs/coast-sim/commit/78f4d735310532a85ccaba903b31de777e33d9ae))
* isolate resource state for factory-created simulations ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* issues with negative merits ([270f72c](https://github.com/CosmicFrontierLabs/coast-sim/commit/270f72c587bf81c70f7e56be7986d9cb175e662f))
* keep executed science attempts in exported plans ([#343](https://github.com/CosmicFrontierLabs/coast-sim/issues/343)) ([429b2f1](https://github.com/CosmicFrontierLabs/coast-sim/commit/429b2f17ef60b0d60503cf23bbce058e72240e63))
* **local-search:** retain history across no-op proposals ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* log noise fixes ([82e9525](https://github.com/CosmicFrontierLabs/coast-sim/commit/82e9525cc41cf7abb348809699aa0562fc473620))
* **momentum:** forecast sequence holds in physical body coordinates ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* more bug fixes ([270f72c](https://github.com/CosmicFrontierLabs/coast-sim/commit/270f72c587bf81c70f7e56be7986d9cb175e662f))
* more bug fixes ([270f72c](https://github.com/CosmicFrontierLabs/coast-sim/commit/270f72c587bf81c70f7e56be7986d9cb175e662f))
* more bug fixes ([270f72c](https://github.com/CosmicFrontierLabs/coast-sim/commit/270f72c587bf81c70f7e56be7986d9cb175e662f))
* more fixes ([270f72c](https://github.com/CosmicFrontierLabs/coast-sim/commit/270f72c587bf81c70f7e56be7986d9cb175e662f))
* **passes:** reach contacts from a parked attitude the PASS scopes forbid ([#352](https://github.com/CosmicFrontierLabs/coast-sim/issues/352)) ([03b2381](https://github.com/CosmicFrontierLabs/coast-sim/commit/03b2381cd9dc435dd76b70161c67ce8641a69107))
* plan predictive idle recovery and handle final-interval crossings ([#257](https://github.com/CosmicFrontierLabs/coast-sim/issues/257)) ([0982190](https://github.com/CosmicFrontierLabs/coast-sim/commit/09821905864182faef0806310b3f8050f15107f8))
* **planner:** preserve mandatory activity reservations ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* **planner:** preserve window reservations and interrupted retries ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* **planner:** recover science around settled activities ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* **planner:** retain feasible later departures in gap search ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* preserve calibration holds when rebuilding retained science ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* preserve desaturation safety scopes during charge trials ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* preserve exact decoder state during reuse ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* preserve fractional times in constraint checks ([#324](https://github.com/CosmicFrontierLabs/coast-sim/issues/324)) ([189eae9](https://github.com/CosmicFrontierLabs/coast-sim/commit/189eae932aef479f31d0693ed6e93401c1cfd43f))
* preserve interrupted target budgets and validate fractional ends ([#289](https://github.com/CosmicFrontierLabs/coast-sim/issues/289)) ([b585177](https://github.com/CosmicFrontierLabs/coast-sim/commit/b585177ac3ea2d13fa6d6217917320c738d7b223))
* preserve moving-target handoffs and admitted science bounds ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* preserve partial-run activity completion ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* preserve sequence visit indices across planning ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* preserve the spacecraft initial pose in planning ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* protect active sequence visits during target validation ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* rank science value before timing preferences ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* reopen interrupted final visits after status queries ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* report momentum recovery disposition accurately ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* reserve charging only for forecast battery deficits ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* reserve decoded incumbent resources in seeded CP-SAT plans ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* reserve payload cleanup before TOO preemption ([#291](https://github.com/CosmicFrontierLabs/coast-sim/issues/291)) ([045e072](https://github.com/CosmicFrontierLabs/coast-sim/commit/045e07255fa59d8a7d7ec98a085d28a9022cbbe2))
* restore momentum and moving-target changes lost in restack ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* retain completion state when reloading executed plans ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* retain engineering roll policy through frame adapters ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* retain feasible plans through momentum repair ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* retain frame geometry when copying dispatch requests ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* retain search-limit history across all replan candidates ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* retain the parent deadline when admitting a sequence ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* retain visit windows on planned sequence steps ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* roll tie tolerance ([#312](https://github.com/CosmicFrontierLabs/coast-sim/issues/312)) ([7d1b7ec](https://github.com/CosmicFrontierLabs/coast-sim/commit/7d1b7ec1351fd900f510ac6327104b41d6ae7f8b))
* **roll:** take roll zero when the Sun is on the pointing axis, not the angle of rounding error ([#354](https://github.com/CosmicFrontierLabs/coast-sim/issues/354)) ([2674c41](https://github.com/CosmicFrontierLabs/coast-sim/commit/2674c41196f425dacf8610537c5421c4c62fd082))
* **safe-mode:** face Z-face panels to the Sun instead of the boresight ([#344](https://github.com/CosmicFrontierLabs/coast-sim/issues/344)) ([ec17404](https://github.com/CosmicFrontierLabs/coast-sim/commit/ec174042595ba558dc0dd47d541364d52237bcec))
* scheduling cadence issue ([#303](https://github.com/CosmicFrontierLabs/coast-sim/issues/303)) ([7cf3e89](https://github.com/CosmicFrontierLabs/coast-sim/commit/7cf3e89b1ed7f5621372685529063f3b23bbb252))
* score planned observations using their recorded visit ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* separate calibration from science metrics ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* skip ground-pass slew calculations when another deadline already wins ([#284](https://github.com/CosmicFrontierLabs/coast-sim/issues/284)) ([33b6355](https://github.com/CosmicFrontierLabs/coast-sim/commit/33b6355ec320a8dac4d103ecf53de9090947bd5d))
* update notebook ([82e9525](https://github.com/CosmicFrontierLabs/coast-sim/commit/82e9525cc41cf7abb348809699aa0562fc473620))
* validate science collection between telemetry ticks ([#292](https://github.com/CosmicFrontierLabs/coast-sim/issues/292)) ([18773b9](https://github.com/CosmicFrontierLabs/coast-sim/commit/18773b948702f3b2fd4d65460cace0a1f4ee4076))


### Performance Improvements

* evaluate placement roll guidance once ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* **exports:** interpolate the Sun direction and compute the J2000 rotation once for the whole series ([#353](https://github.com/CosmicFrontierLabs/coast-sim/issues/353)) ([631d459](https://github.com/CosmicFrontierLabs/coast-sim/commit/631d4597ab1847796766d94210031d11ea92dfcb))
* ground pass prediction peformance update ([#314](https://github.com/CosmicFrontierLabs/coast-sim/issues/314)) ([d998d11](https://github.com/CosmicFrontierLabs/coast-sim/commit/d998d11b4fee8e21b5236d70936a1dbeaa634004))
* **planner:** reuse exact final-chunk solver responses ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* **planner:** reuse exact intermediate chunk responses ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* **planner:** share momentum integrations across repair passes ([0547c61](https://github.com/CosmicFrontierLabs/coast-sim/commit/0547c61e8321dc02b975b5682df1e75c3a7d25a6))
* predict passes only once in `RollingHorizonDITL` ([#313](https://github.com/CosmicFrontierLabs/coast-sim/issues/313)) ([fd06aae](https://github.com/CosmicFrontierLabs/coast-sim/commit/fd06aae8b05231bfcaff0344d4f5c9d2ba0b71c0))
* reduce sampled-runtime overhead without changing scheduling results ([#258](https://github.com/CosmicFrontierLabs/coast-sim/issues/258)) ([aac2140](https://github.com/CosmicFrontierLabs/coast-sim/commit/aac214069ad15d3a403b07112c49290a767dadb0))
* reject score-bound losers before computing deadlines ([#285](https://github.com/CosmicFrontierLabs/coast-sim/issues/285)) ([7e11187](https://github.com/CosmicFrontierLabs/coast-sim/commit/7e11187a802ebcd950e0a564d510a5209ecc2998))
* reuse certified idle escapes and stop rejected momentum forecasts ([#328](https://github.com/CosmicFrontierLabs/coast-sim/issues/328)) ([887932e](https://github.com/CosmicFrontierLabs/coast-sim/commit/887932eca26dea7f4ff2cff4213ab4834a76fddd))
* select the best body roll without ranking all candidates ([#283](https://github.com/CosmicFrontierLabs/coast-sim/issues/283)) ([7d80e07](https://github.com/CosmicFrontierLabs/coast-sim/commit/7d80e07897b29e7f4fbbecc698ce041a1fd0a457))

## [0.9.0](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.8.0...v0.9.0) (2026-08-28)


### Features

* model direction-dependent slew capability ([#247](https://github.com/CosmicFrontierLabs/coast-sim/issues/247)) ([227e810](https://github.com/CosmicFrontierLabs/coast-sim/commit/227e810d0ec58d00a533641c8438ae9df557673d))

## [0.8.0](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.7.0...v0.8.0) (2026-08-25)


### Features

* adopt right-handed spacecraft roll convention ([#240](https://github.com/CosmicFrontierLabs/coast-sim/issues/240)) ([93ae035](https://github.com/CosmicFrontierLabs/coast-sim/commit/93ae035039f7749b254a54434d1b38b79d416d80))
* export external simulation initialization state ([#231](https://github.com/CosmicFrontierLabs/coast-sim/issues/231)) ([9702884](https://github.com/CosmicFrontierLabs/coast-sim/commit/9702884aaa83e848d24e1cb46dbc100f59d3707e))
* export plan-start osculating elements ([#229](https://github.com/CosmicFrontierLabs/coast-sim/issues/229)) ([ace0c7a](https://github.com/CosmicFrontierLabs/coast-sim/commit/ace0c7ac6d4f6cccfed046ffd7b58065d71f348b))
* serialize earth orientation provenance in plans ([#246](https://github.com/CosmicFrontierLabs/coast-sim/issues/246)) ([d454d8b](https://github.com/CosmicFrontierLabs/coast-sim/commit/d454d8b468688d43b91191a71739887fe78b9df6))


### Bug Fixes

* align boresight pitch convention with rust-ephem ([#243](https://github.com/CosmicFrontierLabs/coast-sim/issues/243)) ([81b0efc](https://github.com/CosmicFrontierLabs/coast-sim/commit/81b0efcb5233218d28560f6dd98330f546cb901c))
* keep optimized roll within ACS motion limits ([#235](https://github.com/CosmicFrontierLabs/coast-sim/issues/235)) ([f5de9cb](https://github.com/CosmicFrontierLabs/coast-sim/commit/f5de9cb6773241f4d933e95ab52c578f121e7c2a))
* osculating element model integration ([#239](https://github.com/CosmicFrontierLabs/coast-sim/issues/239)) ([d3067ec](https://github.com/CosmicFrontierLabs/coast-sim/commit/d3067ec8fb45879c724fee73d7f8c19c58308e37))
* preserve attitude continuity after ground passes ([#234](https://github.com/CosmicFrontierLabs/coast-sim/issues/234)) ([afaa937](https://github.com/CosmicFrontierLabs/coast-sim/commit/afaa93704d77e7b561d8ed24dfdcb23421b119e8))
* reject attitude telemetry that exceeds slew-rate limit ([#233](https://github.com/CosmicFrontierLabs/coast-sim/issues/233)) ([84d6bad](https://github.com/CosmicFrontierLabs/coast-sim/commit/84d6bad3861ab43fd89cf3eaec388870f7dde983))
* select reachable safe ground-pass profiles ([#232](https://github.com/CosmicFrontierLabs/coast-sim/issues/232)) ([95849cb](https://github.com/CosmicFrontierLabs/coast-sim/commit/95849cb38a32d2c53790482006cf9dee659355d9))

## [0.7.0](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.6.0...v0.7.0) (2026-07-22)


### Features

* Add default plan output regression check ([#212](https://github.com/CosmicFrontierLabs/coast-sim/issues/212)) ([9eb749d](https://github.com/CosmicFrontierLabs/coast-sim/commit/9eb749d4d5377fc0342083fec4377ef6d96f2461))
* Plan constraint-safe ground station roll phases ([#210](https://github.com/CosmicFrontierLabs/coast-sim/issues/210)) ([9f22995](https://github.com/CosmicFrontierLabs/coast-sim/commit/9f22995b4f9f6648dda9abde24ef051840177a06))
* reward collection time during target selection ([#190](https://github.com/CosmicFrontierLabs/coast-sim/issues/190)) ([24e13ec](https://github.com/CosmicFrontierLabs/coast-sim/commit/24e13ecb12464ca0459383410b44e55032563acd))
* **visualization:** Add Spacecraft 3d model based on configuration parameters ([#122](https://github.com/CosmicFrontierLabs/coast-sim/issues/122)) ([a90d067](https://github.com/CosmicFrontierLabs/coast-sim/commit/a90d067ee01a535d1c3d49f297a69efe724af97f))


### Bug Fixes

* `PlanExecutionMismatchError` from plan/execution bookkeeping drift ([#192](https://github.com/CosmicFrontierLabs/coast-sim/issues/192)) ([ba281e4](https://github.com/CosmicFrontierLabs/coast-sim/commit/ba281e4b4e00e18ca541564d75af18f8fdea2169))
* back to plan schema ([c5c6112](https://github.com/CosmicFrontierLabs/coast-sim/commit/c5c6112b1f1e0a5b06c41cad23ec5850f92a65dd))
* cancel superseded ACS slew commands ([#144](https://github.com/CosmicFrontierLabs/coast-sim/issues/144)) ([ae57f2c](https://github.com/CosmicFrontierLabs/coast-sim/commit/ae57f2cc1d2fbcf46a231261b70087e6ccbaa395))
* clear self.ppt when terminating an immediately-constrained charging PPT ([#182](https://github.com/CosmicFrontierLabs/coast-sim/issues/182)) ([70715d2](https://github.com/CosmicFrontierLabs/coast-sim/commit/70715d2c6f64ec42acc00dc97bd33d2733efe134))
* **documentation:** catch up on updates to documentation ([#176](https://github.com/CosmicFrontierLabs/coast-sim/issues/176)) ([cb76c8b](https://github.com/CosmicFrontierLabs/coast-sim/commit/cb76c8bedcd35d35300fd78d6d730b325fb0e302))
* **documentation:** update documentation for 0.7.0 ([#226](https://github.com/CosmicFrontierLabs/coast-sim/issues/226)) ([6caff3f](https://github.com/CosmicFrontierLabs/coast-sim/commit/6caff3f2b0ed126adcc0dd25993ee02014f8c6df))
* enforce constraint-safe idle holds ([#191](https://github.com/CosmicFrontierLabs/coast-sim/issues/191)) ([dc3987d](https://github.com/CosmicFrontierLabs/coast-sim/commit/dc3987d0617fd48c331eaef9aae467a507653440))
* Enforce full-mission attitude constraints ([#209](https://github.com/CosmicFrontierLabs/coast-sim/issues/209)) ([d008968](https://github.com/CosmicFrontierLabs/coast-sim/commit/d0089689956048719117b12b3dd4637d53f3a5f5))
* export GSP tracking attitude metadata ([#146](https://github.com/CosmicFrontierLabs/coast-sim/issues/146)) ([9315949](https://github.com/CosmicFrontierLabs/coast-sim/commit/9315949f7a4f23f280cf7c43868abeec09e56680))
* export scoped attitude constraint telemetry ([#216](https://github.com/CosmicFrontierLabs/coast-sim/issues/216)) ([20eb451](https://github.com/CosmicFrontierLabs/coast-sim/commit/20eb45124a40477b282c4b8db17a6956e65a2f47))
* keep QueueDITL target state aligned after command churn ([#184](https://github.com/CosmicFrontierLabs/coast-sim/issues/184)) ([fa875db](https://github.com/CosmicFrontierLabs/coast-sim/commit/fa875db2d2a796b556e3b0aef3005aa4b04f31d5))
* log recharge-threshold interruptions as charging ([#213](https://github.com/CosmicFrontierLabs/coast-sim/issues/213)) ([a098b0c](https://github.com/CosmicFrontierLabs/coast-sim/commit/a098b0ca1309b54ae160b2670b81c8004292c50c))
* only guard science dispatch below battery floor ([#188](https://github.com/CosmicFrontierLabs/coast-sim/issues/188)) ([a2bc559](https://github.com/CosmicFrontierLabs/coast-sim/commit/a2bc5597939d1c22aa5a021bc9d830d1a7c41143))
* prevent stale plan entry slew sync ([#166](https://github.com/CosmicFrontierLabs/coast-sim/issues/166)) ([34d42be](https://github.com/CosmicFrontierLabs/coast-sim/commit/34d42be3c801b2825fad00cd5b1375c9d82d40e1))
* refine hard-keepout validation and fault management ([#194](https://github.com/CosmicFrontierLabs/coast-sim/issues/194)) ([a41b914](https://github.com/CosmicFrontierLabs/coast-sim/commit/a41b914e364084b2e79437f3cd1e14a063c3f2bd))
* retry equal-merit target selection ([#175](https://github.com/CosmicFrontierLabs/coast-sim/issues/175)) ([3d3130c](https://github.com/CosmicFrontierLabs/coast-sim/commit/3d3130ce0da9a06054cb31a9671a1c1403a771a7))
* scope ACS constraint logging ([#215](https://github.com/CosmicFrontierLabs/coast-sim/issues/215)) ([d4b571b](https://github.com/CosmicFrontierLabs/coast-sim/commit/d4b571bbbb196754d9e4976238f483894792089e))
* sync plan slew metadata with ACS execution ([#145](https://github.com/CosmicFrontierLabs/coast-sim/issues/145)) ([47d88b3](https://github.com/CosmicFrontierLabs/coast-sim/commit/47d88b35f607d06b2f4d0153437f4a35793c27b6))
* track GSP contacts with configured antenna vector ([#177](https://github.com/CosmicFrontierLabs/coast-sim/issues/177)) ([9e7be74](https://github.com/CosmicFrontierLabs/coast-sim/commit/9e7be74bcb239baf0c0d93e610b2691cc660c57f))
* **type:** fix various mypy errors ([#219](https://github.com/CosmicFrontierLabs/coast-sim/issues/219)) ([8921e54](https://github.com/CosmicFrontierLabs/coast-sim/commit/8921e543496df0aae359b7671c40b560cce09b5f))
* use cheap pass slew trigger estimates ([#198](https://github.com/CosmicFrontierLabs/coast-sim/issues/198)) ([c8c86fc](https://github.com/CosmicFrontierLabs/coast-sim/commit/c8c86fc954079c2e2960f3b13fcea4838730e739))
* validate executed science/contact activity before export ([#169](https://github.com/CosmicFrontierLabs/coast-sim/issues/169)) ([5a85efe](https://github.com/CosmicFrontierLabs/coast-sim/commit/5a85efe0ebaf84b309dc9eda055ab47afad6cdb3))
* validate exported plan entries against ACS execution ([#147](https://github.com/CosmicFrontierLabs/coast-sim/issues/147)) ([daf50ae](https://github.com/CosmicFrontierLabs/coast-sim/commit/daf50ae2f093a600e940559fbfecfd939d7094ef))


### Performance Improvements

* various queue ditl optimizations ([#211](https://github.com/CosmicFrontierLabs/coast-sim/issues/211)) ([ec89809](https://github.com/CosmicFrontierLabs/coast-sim/commit/ec89809c3c1f5d40522570cf67a3da0627678ba7))


### Documentation

* seed quick DITL example targets ([#185](https://github.com/CosmicFrontierLabs/coast-sim/issues/185)) ([e723806](https://github.com/CosmicFrontierLabs/coast-sim/commit/e7238061e214aa0ca5594b350d830e44f5446eef))

## [0.6.0](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.5.0...v0.6.0) (2026-05-17)


### Features

* represent commanded ground-station passes as plan activities ([#139](https://github.com/CosmicFrontierLabs/coast-sim/issues/139)) ([a3ae04b](https://github.com/CosmicFrontierLabs/coast-sim/commit/a3ae04b623944381a2e479ca9c87adab029be4ac))


### Bug Fixes

* render plotly timeline hover times ([#137](https://github.com/CosmicFrontierLabs/coast-sim/issues/137)) ([7fa6a1d](https://github.com/CosmicFrontierLabs/coast-sim/commit/7fa6a1d0c761caafb1114ebbb708e75bb3051601))

## [0.5.0](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.4.1...v0.5.0) (2026-05-14)


### Features

* **slew:** add alternate slew algorithms ([#125](https://github.com/CosmicFrontierLabs/coast-sim/issues/125)) ([5658dc6](https://github.com/CosmicFrontierLabs/coast-sim/commit/5658dc6e6cd880f28a53996c048086193f1582b4))


### Bug Fixes

* revert change to notebook ([49a5b29](https://github.com/CosmicFrontierLabs/coast-sim/commit/49a5b29211eb8e24fcb09902ee017aae1c9e6114))
* **roll:** fix bug where roll angle was changing during observation ([#134](https://github.com/CosmicFrontierLabs/coast-sim/issues/134)) ([936572c](https://github.com/CosmicFrontierLabs/coast-sim/commit/936572c116389d05d0268571d91eab271d68a269))
* **tests:** import refactoring ([#131](https://github.com/CosmicFrontierLabs/coast-sim/issues/131)) ([9f90a26](https://github.com/CosmicFrontierLabs/coast-sim/commit/9f90a2611407eb6dfa15f268859f9daf9874aff3))
* under-collected science plan entries ([#136](https://github.com/CosmicFrontierLabs/coast-sim/issues/136)) ([49a5b29](https://github.com/CosmicFrontierLabs/coast-sim/commit/49a5b29211eb8e24fcb09902ee017aae1c9e6114))

## [0.4.1](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.4.0...v0.4.1) (2026-04-29)


### Bug Fixes

* fixes to annotation of YAML, fix roll constraints bug ([#126](https://github.com/CosmicFrontierLabs/coast-sim/issues/126)) ([10536bb](https://github.com/CosmicFrontierLabs/coast-sim/commit/10536bb2e138659ed4079ad2342ecd4372cb26b9))

## [0.4.0](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.3.0...v0.4.0) (2026-04-24)


### Features

* add radiator support ([#107](https://github.com/CosmicFrontierLabs/coast-sim/issues/107)) ([7c8b8a4](https://github.com/CosmicFrontierLabs/coast-sim/commit/7c8b8a4ef3950a090c8110efd5d5d263c6675a78))
* add support for Telescope definition in payload ([#121](https://github.com/CosmicFrontierLabs/coast-sim/issues/121)) ([172d6f5](https://github.com/CosmicFrontierLabs/coast-sim/commit/172d6f534d37c24ead5df09e292f8551f3722f2c))


### Bug Fixes

* plotly visualization updates ([#114](https://github.com/CosmicFrontierLabs/coast-sim/issues/114)) ([3dd6f67](https://github.com/CosmicFrontierLabs/coast-sim/commit/3dd6f67f63c7c4818fed10f822ab437f73fec7c8))

## [0.3.0](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.2.2...v0.3.0) (2026-04-14)


### Features

* update in_constraint_batch api to match rust_ephem 0.8.0 ([#118](https://github.com/CosmicFrontierLabs/coast-sim/issues/118)) ([3d68eaa](https://github.com/CosmicFrontierLabs/coast-sim/commit/3d68eaadce11bb621da3f1961ce564dd27e8f5fc))


### Bug Fixes

* add orbit constraints to config ([#115](https://github.com/CosmicFrontierLabs/coast-sim/issues/115)) ([1be09d9](https://github.com/CosmicFrontierLabs/coast-sim/commit/1be09d93d10000e92ea59f0339fd7f92b41b340d))

## [0.2.2](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.2.1...v0.2.2) (2026-04-01)


### Bug Fixes

* Star tracker visibility bugs ([#111](https://github.com/CosmicFrontierLabs/coast-sim/issues/111)) ([439227b](https://github.com/CosmicFrontierLabs/coast-sim/commit/439227b53f2f831ae293b37dd3a54f2e852ebf4a))

## [0.2.1](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.2.0...v0.2.1) (2026-03-17)


### Bug Fixes

* bug in star tracker rendering and offsets with roll angle ([#108](https://github.com/CosmicFrontierLabs/coast-sim/issues/108)) ([fb837fd](https://github.com/CosmicFrontierLabs/coast-sim/commit/fb837fd6c7942ff5c349a13a4c2a57ad12bafc0f))

## [0.2.0](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.1.2...v0.2.0) (2026-03-10)


### Features

* add star tracker support ([#98](https://github.com/CosmicFrontierLabs/coast-sim/issues/98)) ([ee418d6](https://github.com/CosmicFrontierLabs/coast-sim/commit/ee418d6c721dded95825304d49eaaf7969d0043a))
* add support for reading/writing configuration in YAML ([#91](https://github.com/CosmicFrontierLabs/coast-sim/issues/91)) ([bfd05df](https://github.com/CosmicFrontierLabs/coast-sim/commit/bfd05df740c23cbc621f8f4c76212914485ec26e))
* fault management refactor ([#99](https://github.com/CosmicFrontierLabs/coast-sim/issues/99)) ([e2a3139](https://github.com/CosmicFrontierLabs/coast-sim/commit/e2a3139e7a176e575f2c4c8ad9dbc91777affd2e))
* improve support for spacecraft roll angles ([#94](https://github.com/CosmicFrontierLabs/coast-sim/issues/94)) ([16c041f](https://github.com/CosmicFrontierLabs/coast-sim/commit/16c041f6444c91b3d06e6ff9c1166cc45fdfa357))
* redo how solar panels are defined ([#95](https://github.com/CosmicFrontierLabs/coast-sim/issues/95)) ([67d1aba](https://github.com/CosmicFrontierLabs/coast-sim/commit/67d1abafbbfa290b8bcb011f86143d9ada09c0df))
* rename `Payload`'s `payload` attribute to `instruments` ([#96](https://github.com/CosmicFrontierLabs/coast-sim/issues/96)) ([0d9dfc1](https://github.com/CosmicFrontierLabs/coast-sim/commit/0d9dfc11d4c74118bed247e80f8c2dc4ede9647e))
* Serialize DITL generated plans to disk ([#104](https://github.com/CosmicFrontierLabs/coast-sim/issues/104)) ([1a4db33](https://github.com/CosmicFrontierLabs/coast-sim/commit/1a4db3398784bdb0856bca29ed6b372817b745f5))
* **targets:** Add slew distance weight to target selection scoring ([#70](https://github.com/CosmicFrontierLabs/coast-sim/issues/70)) ([d74803f](https://github.com/CosmicFrontierLabs/coast-sim/commit/d74803faca89edabebe4a8639bcae6c558ec7ba9))
* **visibility:** add instantaneous field of regard calculator ([#102](https://github.com/CosmicFrontierLabs/coast-sim/issues/102)) ([1345b49](https://github.com/CosmicFrontierLabs/coast-sim/commit/1345b49272b3feb41c015e4b021cbf3e5facb06a))


### Bug Fixes

* Add pass-aware scheduling to prevent observation/pass conflicts ([#82](https://github.com/CosmicFrontierLabs/coast-sim/issues/82)) ([5c49ee6](https://github.com/CosmicFrontierLabs/coast-sim/commit/5c49ee6927d739f4881fe87aee582cb53e0500d0))
* Address three misc bugs missed in previous updates ([#83](https://github.com/CosmicFrontierLabs/coast-sim/issues/83)) ([b1865f8](https://github.com/CosmicFrontierLabs/coast-sim/commit/b1865f8cb51e5409e0065a1051b95a0efe2a9b2a))
* update documentation for 0.2.0 release ([#105](https://github.com/CosmicFrontierLabs/coast-sim/issues/105)) ([b7d113a](https://github.com/CosmicFrontierLabs/coast-sim/commit/b7d113a241ca4f2708bc4ce14f5dc6f0354ecb95))
* **vector:** Use 180° threshold in roll_over_angle for shortest path ([#78](https://github.com/CosmicFrontierLabs/coast-sim/issues/78)) ([536df89](https://github.com/CosmicFrontierLabs/coast-sim/commit/536df890ef36e9e2902f199a92e161b39e02ada8))


### Performance Improvements

* optimize emergency charging pointing search ([#74](https://github.com/CosmicFrontierLabs/coast-sim/issues/74)) ([7c34ef4](https://github.com/CosmicFrontierLabs/coast-sim/commit/7c34ef4550f6a521fc9a29eb448747446c35fa7b))
* Use rust-ephem 0.3.0 direct array access for sun/moon/earth positions ([#72](https://github.com/CosmicFrontierLabs/coast-sim/issues/72)) ([73ce95a](https://github.com/CosmicFrontierLabs/coast-sim/commit/73ce95acf524782c855d968c1bc6111775bc2470))
* Vectorize solar panel illumination calculations ([#65](https://github.com/CosmicFrontierLabs/coast-sim/issues/65)) ([b741afd](https://github.com/CosmicFrontierLabs/coast-sim/commit/b741afd63b1328021550e56943bb99d87a7fc91d))

## [0.1.2](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.1.1...v0.1.2) (2025-12-18)


### Bug Fixes

* image in PyPI ([#59](https://github.com/CosmicFrontierLabs/coast-sim/issues/59)) ([022a853](https://github.com/CosmicFrontierLabs/coast-sim/commit/022a853299a755f3fc866a66cb9dd5c2dd506377))

## [0.1.1](https://github.com/CosmicFrontierLabs/coast-sim/compare/v0.1.0...v0.1.1) (2025-12-18)


### Bug Fixes

* issues with namespace and build errors ([#56](https://github.com/CosmicFrontierLabs/coast-sim/issues/56)) ([8a89a10](https://github.com/CosmicFrontierLabs/coast-sim/commit/8a89a10b0585c4551c5b4a1c5b1507ef29108f7b))
* **visualization:** improve skyplot ([#58](https://github.com/CosmicFrontierLabs/coast-sim/issues/58)) ([080952a](https://github.com/CosmicFrontierLabs/coast-sim/commit/080952a570501e8a343c08e02627c0148e2e5a2f))

## 0.1.0 (2025-12-18)


### Features

* Add release please and start doing releases to PyPI ([#49](https://github.com/CosmicFrontierLabs/coast-sim/issues/49)) ([35258c6](https://github.com/CosmicFrontierLabs/coast-sim/commit/35258c641a73709a28a2330f51bf0edd2c55e9d7))
* add safe mode indicator to timeline plot ([#26](https://github.com/CosmicFrontierLabs/coast-sim/issues/26)) ([e42f050](https://github.com/CosmicFrontierLabs/coast-sim/commit/e42f0500de86c435efa51b149a8dae4fc856dbe7))
* add some basic github workflows ([277c103](https://github.com/CosmicFrontierLabs/coast-sim/commit/277c103a87993a327bf55f48bfc491ae6cbb4b8f))
* first commit of conops simulator ([852b650](https://github.com/CosmicFrontierLabs/coast-sim/commit/852b650082b4501fd755c1d6be341efbedccd728))
* remove print statements in favor of logging ([#38](https://github.com/CosmicFrontierLabs/coast-sim/issues/38)) ([0a1108a](https://github.com/CosmicFrontierLabs/coast-sim/commit/0a1108a511bd21fb7d197b1cd48e3865b9c03f3b))


### Bug Fixes

* actions ([7d8d19c](https://github.com/CosmicFrontierLabs/coast-sim/commit/7d8d19c1067d9442bca7be058d58bed5966c2038))
* add release-please config ([#53](https://github.com/CosmicFrontierLabs/coast-sim/issues/53)) ([7f786dd](https://github.com/CosmicFrontierLabs/coast-sim/commit/7f786dd7f391bdb598ad2386658dcf55411203d3))
* don't self host tests ([d515df6](https://github.com/CosmicFrontierLabs/coast-sim/commit/d515df63348ea11985402afc8b54c6ffac1d9939))
* fix plotting of charging ppts in ditl timeline ([#30](https://github.com/CosmicFrontierLabs/coast-sim/issues/30)) ([81cc720](https://github.com/CosmicFrontierLabs/coast-sim/commit/81cc72050f9554a1defc1063dbb52a118074b71e))
* formatting issues ([d5b5e42](https://github.com/CosmicFrontierLabs/coast-sim/commit/d5b5e420905ecb819533228cd52ea577657ddca6))
* lint action ([cebc3e8](https://github.com/CosmicFrontierLabs/coast-sim/commit/cebc3e80c78b46b94d0a0d489879c859a9555794))
* random docs stuff ([#46](https://github.com/CosmicFrontierLabs/coast-sim/issues/46)) ([2fae72c](https://github.com/CosmicFrontierLabs/coast-sim/commit/2fae72c01a6ba7016ea190f02f52c747e20731f5))
* remove rust mention ([ece0813](https://github.com/CosmicFrontierLabs/coast-sim/commit/ece08133ffd305130f10d36a89f64203ef31723e))
* remove skyconstraints import ([f5d010c](https://github.com/CosmicFrontierLabs/coast-sim/commit/f5d010c3f32263a69f05249336ed663c536bec8d))
* tests and updated code ([1ff768a](https://github.com/CosmicFrontierLabs/coast-sim/commit/1ff768a6a6a442dcafab2e070e3108faba543ccb))
* updates to examples ([cfea209](https://github.com/CosmicFrontierLabs/coast-sim/commit/cfea209d9d20a2229daf42c76ede33760ff9f6cd))
* use uv instead of pip ([1c9a500](https://github.com/CosmicFrontierLabs/coast-sim/commit/1c9a50050b72679c0be96613001a9fa38a8cfb4e))


### Documentation

* add sphinx docs ([#43](https://github.com/CosmicFrontierLabs/coast-sim/issues/43)) ([159c692](https://github.com/CosmicFrontierLabs/coast-sim/commit/159c692a0c30e5e8899a4f9c4af9e955a4f78442))
