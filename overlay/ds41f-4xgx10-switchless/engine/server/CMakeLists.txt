add_executable(dsgb10_rank main.cpp cmd.cpp serve.cpp)
target_link_libraries(dsgb10_rank PRIVATE dsmodel)
if(DSGB10_NATIVE_VISION)
  target_sources(dsgb10_rank PRIVATE native_vision.cu)
  target_compile_definitions(dsgb10_rank PRIVATE DSGB10_NATIVE_VISION=1)
  target_link_libraries(dsgb10_rank PRIVATE dsv)
endif()
# low-power waits (main.cpp): the CUDA driver library's sched_yield() calls bind to the executable's
target_link_options(dsgb10_rank PRIVATE "LINKER:--export-dynamic-symbol=sched_yield")
add_executable(weave_model tests/weave_model.cpp)  # the interleave's decisions (weave.h), model checked
