if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--selftest"]:
        from check_engine import check
        check()
    else:
        from socratic_method.atlas.engine import main
        main()
