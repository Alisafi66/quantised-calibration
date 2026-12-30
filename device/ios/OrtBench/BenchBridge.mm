#import "BenchBridge.h"

#include <cstdio>
#include <unistd.h>
#include <vector>

extern "C" int bench_main(int argc, char **argv);

@implementation BenchBridge

+ (NSString *)runWithArguments:(NSArray<NSString *> *)arguments {
  NSString *capture = [NSTemporaryDirectory()
      stringByAppendingPathComponent:@"bench_stdout.txt"];

  fflush(stdout);
  int saved = dup(fileno(stdout));
  FILE *redirected = freopen(capture.fileSystemRepresentation, "w", stdout);
  if (redirected == NULL) {
    close(saved);
    return @"could not redirect stdout";
  }

  std::vector<std::string> owned;
  owned.reserve(arguments.count + 1);
  owned.emplace_back("bench");
  for (NSString *a in arguments) owned.emplace_back(a.UTF8String);

  std::vector<char *> argv;
  argv.reserve(owned.size());
  for (auto &s : owned) argv.push_back(const_cast<char *>(s.c_str()));

  const int status = bench_main(static_cast<int>(argv.size()), argv.data());

  fflush(stdout);
  dup2(saved, fileno(stdout));
  close(saved);

  NSString *out = [NSString stringWithContentsOfFile:capture
                                            encoding:NSUTF8StringEncoding
                                               error:nil];
  if (status != 0)
    return [NSString stringWithFormat:@"bench_main exited %d\n%@", status,
                                      out ?: @""];
  return out ?: @"";
}

@end
