// Compile Metal source files into single- or multi-kernel MTLBinaryArchive files.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void print_usage(const char *prog) {
    std::fprintf(stderr,
        "Usage: %s [--info] [--entry NAME ...] [--all-entries] [--msl 3.1|3.2|4.0] [--out PATH] file.metal [...]\n",
        prog);
}

static bool parse_msl_version(const char *text, MTLLanguageVersion *out) {
    if (std::strcmp(text, "3.1") == 0) {
        *out = MTLLanguageVersion3_1;
        return true;
    }
    if (std::strcmp(text, "3.2") == 0) {
        *out = MTLLanguageVersion3_2;
        return true;
    }
    if (std::strcmp(text, "4.0") == 0) {
        *out = MTLLanguageVersion4_0;
        return true;
    }
    return false;
}

static std::string json_escape(const char *input) {
    std::string out;
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(input); *p != '\0'; ++p) {
        unsigned char c = *p;
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        bool info_only = false;
        bool all_entries = false;
        std::vector<const char *> entries;
        const char *msl_str = "4.0";
        const char *out_path = nullptr;
        std::vector<const char *> inputs;

        for (int i = 1; i < argc; ++i) {
            const char *arg = argv[i];
            if (std::strcmp(arg, "--info") == 0) {
                info_only = true;
            } else if (std::strcmp(arg, "--all-entries") == 0) {
                all_entries = true;
            } else if (std::strcmp(arg, "--entry") == 0) {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "Missing value for --entry\n");
                    return 2;
                }
                entries.push_back(argv[++i]);
            } else if (std::strcmp(arg, "--msl") == 0) {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "Missing value for --msl\n");
                    return 2;
                }
                msl_str = argv[++i];
            } else if (std::strcmp(arg, "--out") == 0) {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "Missing value for --out\n");
                    return 2;
                }
                out_path = argv[++i];
            } else if (std::strcmp(arg, "-h") == 0 || std::strcmp(arg, "--help") == 0) {
                print_usage(argv[0]);
                return 0;
            } else if (arg[0] == '-') {
                std::fprintf(stderr, "Unknown option: %s\n", arg);
                print_usage(argv[0]);
                return 2;
            } else {
                inputs.push_back(arg);
            }
        }

        if (all_entries && !entries.empty()) {
            std::fprintf(stderr, "--all-entries cannot be combined with --entry\n");
            return 2;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "MTLCreateSystemDefaultDevice() returned nil\n");
            return 1;
        }

        if (info_only) {
            MTLSize max_threads = [device maxThreadsPerThreadgroup];
            NSUInteger product = max_threads.width;
            if (max_threads.height > product) {
                product = max_threads.height;
            }
            if (max_threads.depth > product) {
                product = max_threads.depth;
            }
            std::string name_escaped = json_escape([[device name] UTF8String]);
            std::printf("{\"device\": \"%s\", \"max_threads_per_threadgroup\": %lu}\n",
                        name_escaped.c_str(),
                        static_cast<unsigned long>(product));
            return 0;
        }

        if (inputs.empty()) {
            print_usage(argv[0]);
            return 2;
        }
        if (out_path != nullptr && inputs.size() != 1) {
            std::fprintf(stderr, "--out may only be used with a single input file\n");
            return 2;
        }

        MTLLanguageVersion lang_version = MTLLanguageVersion4_0;
        if (!parse_msl_version(msl_str, &lang_version)) {
            std::fprintf(stderr, "Unsupported --msl version '%s' (expected 3.1, 3.2, or 4.0)\n", msl_str);
            return 2;
        }

        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = lang_version;
        if (!all_entries && entries.empty()) {
            entries.push_back("probe");
        }

        for (const char *input_cstr : inputs) {
            @autoreleasepool {
                NSError *error = nil;
                NSString *in_path = [NSString stringWithUTF8String:input_cstr];
                NSString *source = [NSString stringWithContentsOfFile:in_path
                                                           encoding:NSUTF8StringEncoding
                                                              error:&error];
                if (!source) {
                    std::fprintf(stderr, "Failed to read '%s': %s\n",
                                 input_cstr, [[error localizedDescription] UTF8String]);
                    return 3;
                }

                id<MTLLibrary> lib = [device newLibraryWithSource:source options:options error:&error];
                if (!lib) {
                    std::fprintf(stderr, "Failed to compile '%s': %s\n",
                                 input_cstr, [[error localizedDescription] UTF8String]);
                    return 4;
                }

                std::vector<std::string> selected_entries;
                if (all_entries) {
                    NSArray<NSString *> *fn_names = [lib functionNames];
                    for (NSString *fn_name in fn_names) {
                        selected_entries.emplace_back([fn_name UTF8String]);
                    }
                    std::sort(selected_entries.begin(), selected_entries.end());
                    if (selected_entries.empty()) {
                        std::fprintf(stderr, "No functions found in '%s'\n", input_cstr);
                        return 5;
                    }
                } else {
                    for (const char *entry_cstr : entries) {
                        selected_entries.emplace_back(entry_cstr);
                    }
                }

                MTLBinaryArchiveDescriptor *arch_desc = [MTLBinaryArchiveDescriptor new];
                id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:arch_desc error:&error];
                if (!archive) {
                    std::fprintf(stderr, "Failed to create binary archive: %s\n",
                                 [[error localizedDescription] UTF8String]);
                    return 6;
                }

                for (const std::string &entry_std : selected_entries) {
                    NSString *entry_ns = [NSString stringWithUTF8String:entry_std.c_str()];
                    id<MTLFunction> fn = [lib newFunctionWithName:entry_ns];
                    if (!fn) {
                        std::fprintf(stderr, "Entry function '%s' not found in '%s'\n",
                                     entry_std.c_str(), input_cstr);
                        return 5;
                    }

                    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
                    desc.computeFunction = fn;

                    if (![archive addComputePipelineFunctionsWithDescriptor:desc error:&error]) {
                        std::fprintf(stderr, "Failed to add compute pipeline '%s' for '%s': %s\n",
                                     entry_std.c_str(), input_cstr, [[error localizedDescription] UTF8String]);
                        return 7;
                    }
                }

                NSString *target_ns = out_path != nullptr
                    ? [NSString stringWithUTF8String:out_path]
                    : [in_path stringByAppendingPathExtension:@"archive"];
                NSURL *url = [NSURL fileURLWithPath:target_ns];
                if (![archive serializeToURL:url error:&error]) {
                    std::fprintf(stderr, "Failed to write archive '%s': %s\n",
                                 [target_ns UTF8String], [[error localizedDescription] UTF8String]);
                    return 8;
                }
            }
        }
    }
    return 0;
}
