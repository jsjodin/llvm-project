% A stub of the standard library module time. The declarations are those
% of the library reference manual (22.01), and monotonic_nanoseconds, a
% Merkurius extension; see README.md. clock, clocks_per_sec, time,
% difftime, times and clk_tck are C's; localtime, gmtime, mktime and
% asctime are declared only.

:- module time.
:- interface.

:- import_module io.
:- import_module maybe.

:- type clock_t == int.

:- type tms
    --->    tms(clock_t, clock_t, clock_t, clock_t).

:- type time_t.

:- type tm
    --->    tm(
                tm_year :: int,
                tm_mon  :: int,
                tm_mday :: int,
                tm_hour :: int,
                tm_min  :: int,
                tm_sec  :: int,
                tm_yday :: int,
                tm_wday :: int,
                tm_dst  :: maybe(dst)
            ).

:- type dst
    --->    standard_time
    ;       daylight_time.

:- type time_error
    --->    time_error(string).

:- pred clock(clock_t::out, io::di, io::uo) is det.
:- func clocks_per_sec = int.
:- pred time(time_t::out, io::di, io::uo) is det.
:- pred times(tms::out, clock_t::out, io::di, io::uo) is det.
:- func clk_tck = int.
:- func difftime(time_t, time_t) = float.
:- pred localtime(time_t::in, tm::out, io::di, io::uo) is det.
:- func gmtime(time_t) = tm.
:- pred mktime(tm::in, time_t::out, io::di, io::uo) is det.
:- func asctime(tm) = string.

    % monotonic_nanoseconds(Nanoseconds, !IO):
    %
    % A Merkurius extension. The time, in nanoseconds, of a clock that
    % never goes back, from a start that does not change while the program
    % runs, C's CLOCK_MONOTONIC. It is for measuring how long something
    % takes: the difference of two readings. Code running on a GPU reads
    % its GPU's clock, whose start is not the host's, so only readings in
    % one place may be compared.
    %
:- pred monotonic_nanoseconds(int::out, io::di, io::uo) is det.

:- implementation.

:- import_module exception.
:- import_module int.

    % Calendar time as C's time_t, which is an integer of seconds on the
    % targets so far. It is an equivalence of a primitive type, so that a
    % module that imports time loads nothing more for it.
:- type time_t == int.

:- pragma foreign_decl("C", local, "
#include <stdint.h>
#include <time.h>

/* times and sysconf are the host's: a GPU's compile of times or clk_tck
   reports that it calls what the device does not have. */
#ifdef __AMDGPU__
void merk_device_uncaught_exception(const char *exception)
    __attribute__((noreturn));
#define merk_library_error merk_device_uncaught_exception
#else
#include <sys/times.h>
#include <unistd.h>
void merk_library_error(const char *exception) __attribute__((noreturn));
#endif
").

% A time that cannot be obtained throws time_error, as the manual says; its
% message is ours, as the manual does not give one.
clock(Clock, !IO) :-
    c_clock(Clock, !IO),
    ( if Clock = -1 then
        throw(time_error("the processor time is not available"))
    else
        true
    ).

:- pred c_clock(int::out, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    c_clock(Clock::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Clock = (MR_Integer) clock();
").

:- pragma foreign_proc("C",
    clocks_per_sec = (N::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    N = (MR_Integer) CLOCKS_PER_SEC;
").

time(Time, !IO) :-
    c_time(Time, !IO),
    ( if Time = -1 then
        throw(time_error("the calendar time is not available"))
    else
        true
    ).

:- pred c_time(int::out, io::di, io::uo) is det.
:- pragma foreign_proc("C",
    c_time(Time::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Time = (MR_Integer) time(NULL);
").

times(tms(User, System, ChildUser, ChildSystem), Elapsed, !IO) :-
    c_times(User, System, ChildUser, ChildSystem, Elapsed, !IO),
    ( if Elapsed = -1 then
        throw(time_error("the processor times are not available"))
    else
        true
    ).

:- pred c_times(int::out, int::out, int::out, int::out, int::out,
    io::di, io::uo) is det.
:- pragma foreign_proc("C",
    c_times(User::out, System::out, ChildUser::out, ChildSystem::out,
        Elapsed::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    struct tms t;
    Elapsed = (MR_Integer) times(&t);
    User = (MR_Integer) t.tms_utime;
    System = (MR_Integer) t.tms_stime;
    ChildUser = (MR_Integer) t.tms_cutime;
    ChildSystem = (MR_Integer) t.tms_cstime;
").

:- pragma foreign_proc("C",
    clk_tck = (N::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    N = (MR_Integer) sysconf(_SC_CLK_TCK);
").

:- pragma foreign_proc("C",
    difftime(Time1::in, Time0::in) = (Seconds::out),
    [will_not_call_merkurius, promise_pure, thread_safe],
"
    Seconds = difftime((time_t) Time1, (time_t) Time0);
").

% The clock cannot fail where CLOCK_MONOTONIC is defined; if it does, the
% program stops, as a GPU's would, rather than every caller needing a
% handler.
:- pragma foreign_proc("C",
    monotonic_nanoseconds(Nanoseconds::out, _IO0::di, _IO::uo),
    [will_not_call_merkurius, may_throw_exception, promise_pure, thread_safe],
"
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) {
        merk_library_error(
            \"time.time_error(\\\"the monotonic clock is not available\\\")\");
    }
    Nanoseconds = (MR_Integer) t.tv_sec * 1000000000 + (MR_Integer) t.tv_nsec;
").
